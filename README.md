# profile_translator v0.1.0

把 `synthetic_profile_generator` 生成的合成 PSCI 患者档案 JSON，转换为**干净、扁平、可直接用于标准化患者（SP）场景替换的单患者译文 JSON（`<case>.translated.json`）**，让不同尺寸的 LLM（gpt-4o、DeepSeek-R1、Qwen3-8B/9B 等）都能准确理解临床与功能边界并稳定扮演患者。

- **严格双文件夹、一患一档、零冗余文件**：一键生成管线在输出根目录下**只**创建两个干净文件夹——`synthetic/`（存放每位患者的原始生成器 JSON，如 `syn_0001.json`）与 `translated/`（存放每位患者翻译补全后的干净 JSON，如 `syn_0001.translated.json`），不附加任何外层包装、哈希冗余或多余汇总文件。
- **Section 3.8（日常节奏、具体生活片段、习惯心态与交往风格）强制输出**：连同临床板块的 9 项个人叙述，共 **13 项个人叙述**在正式导出中全部强制补全与校验，在 `translated/<case>.translated.json` 中固定输出为 `8_personal_routines_and_style`，渲染为患者专属的 `## 3.8 Personal routines, experiences and interaction style (patient only)`（绝不向治疗师端泄漏）。
- **精简 `7_self_perception`**：翻译后的 JSON 自动剔除 Stage-1 内部采样提示字段 `salient_bottleneck_hints`，仅保留 `awareness`、`own_words_main_complaint`、`biggest_worry`、`rehab_goal`、`strategies_in_use` 五项核心内容。

---

## 一键生成双文件夹患者档案（`synthetic/` + `translated/`）

配置好 `OPENAI_API_KEY`（或 `OPENROUTER_API_KEY`）后，一条命令即可按 **Axis A（卒中严重度）× Axis B（认知状态）× 病程分期** 分层采样新患者，补全全部 **13 项个人叙述**（含强制 Section 3.8）与患者个人意愿（`patient_agenda`），并在目标目录下仅输出 `synthetic/` 与 `translated/` 两个文件夹：

```powershell
# 1. 在仓库根目录创建 .env（或在终端环境变量中设置）：
#    OPENAI_API_KEY=your_openai_api_key_here
#    （可选：设置 OPENAI_MODEL=gpt-4o；同样兼容 OPENROUTER_API_KEY）

# 2. 一键生成 1 名分层合成患者 -> output/synthetic/syn_0001.json 与 output/translated/syn_0001.translated.json
#    （重复运行会自动顺延为 syn_0002、syn_0003……绝不覆盖旧患者，也不产生多余套娃文件夹）
python -B profile_translator/tools/generate_profiles.py

# 3. 一键生成 3 名不同分层患者
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 20261215 --out-dir output

# 4. 指定特定 Axis A × Axis B 分层（例如：轻度卒中 + 重度血管性认知障碍 Major VCI）
python -B profile_translator/tools/generate_profiles.py --n 2 --stratum mild_stroke_major_vci --out-dir output

# 5. 一次性均衡覆盖全部 12 个分层单元格（3 卒中严重度 × 2 认知状态 × 2 病程期）
python -B profile_translator/tools/generate_profiles.py --n 12 --seed 20261215 --out-dir output/balanced_12

# 6. 离线模板模式测试（不调用 API，使用本地模板补全全部 13 项叙述与个人意愿）
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 42 --persona-mode local --out-dir output/offline_3

# 7. 已有原始 Stage-1 JSON 时，直接用 translate.py --clean-dir 仅输出干净的 <case>.translated.json
python -B profile_translator/translate.py --input output/synthetic --persona-mode llm --agenda-mode llm --clean-dir output/translated
```

### 输出目录结构（无多余文件）

```text
output/
├── synthetic/
│   ├── syn_0001.json              # 生成器产出的原始结构化患者数据（含完整 Axis A × Axis B stratum）
│   └── syn_0002.json
└── translated/
    ├── syn_0001.translated.json   # 翻译并补全 13 项叙述 + patient_agenda 后的干净患者档案
    └── syn_0002.translated.json
```

---

## Axis A × Axis B 分层设计说明（为什么 `stratum` 组合卒中严重度与认知状态）

在卒中后认知障碍（PSCI）临床队列中，**急性发病时的卒中神经功能缺损严重度（Axis A：`stroke.severity`，即入院 NIHSS 分级 `mild` / `moderate` / `severe`）**与**卒中后认知障碍程度（Axis B：`cognition.overall`，`mild_vci` / `major_vci`）**之间只有**概率相关性（通过比值比 OR 与临床通路关联），而不存在一比一的绝对决定关系**：

- **轻度卒中也可能出现 Major VCI（`mild_stroke_major_vci`）**：例如既往复发卒中（`recurrent_stroke`）、皮质下小血管病累积负荷（`subcortical_svd`）、丘脑等关键部位梗死（`strategic_infarct`）或较低认知储备（生成器 Gate 1 `G1.11` 机制通路）。
- **重度卒中也可能维持在 Mild VCI（`severe_stroke_mild_vci`）**：例如局灶运动缺损较重但语言与执行功能网络相对保留、认知储备较高的患者。

如果使用无约束的自然随机抽样（`--mode natural`），样本会集中于最常见的模态组合，且 `stratum.locks` 为空。因此，`generate_profiles.py` **默认采用 12 格分层配额抽样**（3 级 `stroke_severity` × 2 级 `cognitive_status` × 2 个恢复分期 `subacute` / `chronic`），通过五层 DAG 精确条件拒绝采样自动锁定并写入清晰的 `stratum` 信息：

```json
"stratum": {
  "cell": "mild_stroke_major_vci_chronic",
  "stroke_severity": "mild",
  "cognitive_status": "major_vci",
  "phase": "chronic",
  "locks": [
    "2_stroke_severity_course.nihss_severity=mild",
    "3_cognition.overall_vci=major_vci",
    "2_stroke_severity_course.phase=chronic"
  ]
}
```

常用分层控制命令：

```powershell
# 指定 6 格 Axis A × Axis B 组合（自动在 subacute / chronic 间分层）：
#   可选值：mild_stroke_mild_vci, mild_stroke_major_vci,
#          moderate_stroke_mild_vci, moderate_stroke_major_vci,
#          severe_stroke_mild_vci, severe_stroke_major_vci
python -B profile_translator/tools/generate_profiles.py --n 2 --stratum mild_stroke_major_vci

# 指定完整 12 格名称（同时锁定恢复期 subacute 或 chronic）：
python -B profile_translator/tools/generate_profiles.py --n 1 --stratum severe_stroke_mild_vci_subacute

# 使用预设的 3×2 骨干配额文件（对 mild_stroke_major_vci 显式拆分复发与关键部位梗死通路）：
python -B profile_translator/tools/generate_profiles.py --quota-file synthetic_profile_generator/presets/quota_3x2_backbone.yaml --out-dir output/backbone_12

# 如需按流行病学自然先验做无锁定抽样（翻译器仍会自动根据档案推导并补齐 stratum 字段，绝不留空）：
python -B profile_translator/tools/generate_profiles.py --n 5 --mode natural --out-dir output/natural_5
```

---

## 干净 `translated` JSON 文件结构（`<case>.translated.json`）

每个 `translated/<case>.translated.json` 文件仅描述**单个患者**，顶层直接就是清晰的业务板块，无任何外层套娃或原始档案重复拷贝：

- `id`: 患者编号（如 `"SYN-0001"`）
- `stratum`: 分层信息（`cell`、`stroke_severity`、`cognitive_status`、`phase`、`locks`）
- `1_basic_info`: 基本人口学、家庭照护角色译文及强制个人叙述 `pre_stroke_work_and_roles`
- `2_stroke_severity_course`: 卒中分型、病程、入院 NIHSS 与当前 mRS 解释短语、残留体征及强制叙述 `residual_physical_problems`
- `3_cognition`: 总体 VCI 水平、五大认知域表现、MoCA 筛查记录说明与病程走向
- `4_daily_life_func`: 自理与认知 IADL（金钱、服药、预约、购物）、工作状态及强制叙述 `mobility_and_social_change`、`who_helps_and_how`
- `5_emotion_associated`: 情绪、焦虑、疲劳、睡眠及强制叙述 `personality_or_behaviour_change`
- `6_communication`: 失语、找词与自我修正、对话跟进、话题维持、交谈耐力与轮次长度
- `7_self_perception`: **已移除 `salient_bottleneck_hints`**，固定仅含 5 个键：
  1. `awareness`（对自身困难的觉察程度）
  2. `own_words_main_complaint`（第三人称表述的患者自身主诉）
  3. `biggest_worry`（最担心的事）
  4. `rehab_goal`（康复愿望/目标）
  5. `strategies_in_use`（已在使用的日常应对习惯）
- `8_personal_routines_and_style`（**强制输出，对应 Section 3.8**，4 个键全部必填非空）：
  1. `everyday_rhythm` -> 渲染为 `- Everyday rhythm: ...`
  2. `familiar_moment` -> 渲染为 `- A familiar moment: ...`
  3. `habitual_outlook` -> 渲染为 `- Habitual outlook: ...`
  4. `interpersonal_style` -> 渲染为 `- Interpersonal style: ...`
- `patient_agenda`（直接内嵌的患者私有意愿，0–5 条）：
  ```json
  {
    "guidance": "These are things you care about. When it feels natural, they may show in what you say, choose or turn down...",
    "items": [
      "Keeping steady energy through the afternoon by pacing morning errands.",
      "Holding on to everyday independence without putting extra strain on your spouse."
    ]
  }
  ```

### 用 `translated` JSON 直接拼接场景提示词（Python 示例）

`core.bundle.splice_scenario_prompts` 与 `core.renderer.build_section3_json` 均**直接接受** `translated/<case>.translated.json`：

```python
import json
from pathlib import Path
from core.bundle import compute_finalized_manifest_hashes, splice_scenario_prompts

translated_doc = json.loads(Path("output/translated/syn_0001.translated.json").read_text(encoding="utf-8"))
patient_tpl = Path("scenario_template/patient.txt").read_text(encoding="utf-8")
therapist_tpl = Path("scenario_template/therapist.txt").read_text(encoding="utf-8")

# 自动生成包含 3.1-3.8 的患者端 Section 3、患者端 [Patient Agenda]，以及仅含 3.1-3.3 的治疗师端 Section 3
new_patient_txt, new_therapist_txt = splice_scenario_prompts(
    patient_tpl, therapist_tpl, translated_doc
)
hashes = compute_finalized_manifest_hashes(new_patient_txt, new_therapist_txt)
```

---

## API 密钥与双后端兼容（OpenAI & OpenRouter）

`translate.py` 与 `tools/generate_profiles.py` 按以下顺序自动发现凭据（可通过 `--provider {auto,openai,openrouter}` 显式指定）：

1. 依次在环境变量、仓库根目录 `.env`、`profile_translator/.env`、`patient_simulator/.env` 中检查 **`OPENAI_API_KEY`**。检测到时自动请求 `https://api.openai.com/v1/chat/completions`（默认模型 `gpt-4o`，可通过 `OPENAI_MODEL` 覆盖），采用标准 OpenAI Strict Structured Outputs（`json_schema` + `strict: true`），不发送任何 OpenRouter 专属字段。
2. 未设置 `OPENAI_API_KEY` 时，按相同路径顺序检查 **`OPENROUTER_API_KEY`**，完整保留 OpenRouter 模型、推理强度与路由配置。

---

## 十三项个人叙述强制验收（含 Section 3.8）与角色可见性

`translate.py` 与一键脚本在正式导出前严格校验 `spec/field_routing.json` 中登记的 **13 个 `0C` 个人叙述字段**（9 项临床板块叙述 + 4 项 `8_personal_routines_and_style` Section 3.8 叙述）：

| 选项 | 行为 |
|---|---|
| `--persona-mode check`（`translate.py` 默认） | 先按 ID 应用可选的 `--patches`（兼容 13 键新补丁、旧 `persona_instantiation.*` 键名及历史 9 键补丁），再检查全部 13 项；任一缺项或矛盾均阻止正式导出。 |
| `--persona-mode local` | 离线使用 Stage-2 范例库或纯标准库回退模板补齐 13 项中的空白项（若输入含历史 `persona_instantiation` 列表习惯，自动无损归并为单行文本）。 |
| `--persona-mode llm --llm-mode auto` | 仅向配置的 OpenAI / OpenRouter 模型在一次结构化请求中补齐缺失的叙述项，全部 13 项均通过第三人称、单行、禁术语/量表分、无照护/活动矛盾检查。 |
| `--persona-mode draft --llm-mode off` | 离线草稿预览不完整档案，不作为正式发布产物。 |

### Section 3 角色可见性（3.1–3.8）

| 小节 | 源板块 | patient.txt | therapist.txt |
|---|---|---|---|
| 3.1 Basic information | `1_basic_info` | 有 | 有 |
| 3.2 Stroke and course | `2_stroke_severity_course`（+ 合并症） | 有 | 有 |
| 3.3 Cognitive profile | `3_cognition` | 有 | 有 |
| 3.4 Impact on daily life | `4_daily_life_func` | 有 | 无 |
| 3.5 Associated problems | `5_emotion_associated` | 有 | 无 |
| 3.6 The patient's own view | `7_self_perception`（无 `salient_bottleneck_hints`） | 有 | 无 |
| 3.7 Communication | `6_communication` | 有 | 无 |
| **3.8 Personal routines, experiences and interaction style** | **`8_personal_routines_and_style`（强制 4 项）** | **有（强制）** | **无（严禁泄漏）** |

---

## 四级字段分流（`spec/field_routing.json`，60 个临床叶节点 + 4 个 Section 3.8 叶节点）

| Tier | 数量 | 字段 | JSON | TXT |
|---|---|---|---|---|
| 0A | 11 | age, sex, ethnicity, education_years, language, married, living_with_family, living_with_helper, hypertension, hyperlipidaemia, diabetes | 原值、原生类型 | 3.1 轻量拼接；3.2 `Other health` 汇总合并症 |
| 0B | 5 | chronic_subphase, time_since_stroke_months, time_since_stroke_years, major_vci_pathway, salient_bottleneck_hints | 病程与通路保留；`salient_bottleneck_hints` 在 `translated` JSON 中自动移除 | 病程按月/年去重；内部抽样控制键不写入提示词 |
| 0C | **13** | `pre_stroke_work_and_roles`, `residual_physical_problems`, `mobility_and_social_change`, `who_helps_and_how`, `personality_or_behaviour_change`, `own_words_main_complaint`, `biggest_worry`, `rehab_goal`, `strategies_in_use`, **`everyday_rhythm`**, **`familiar_moment`**, **`habitual_outlook`**, **`interpersonal_style`** | 正式导出前全部 13 项强制非空并通过一致性与隐私校验 | 渲染至对应 3.1、3.2、3.4、3.5、3.6 与 **3.8** 小节 |
| 1 | 3 | nihss_score, mrs_current, moca_total | 确定性量表解释模板（含原分值） | NIHSS 明确为急性发病入院时；mRS 当前日常独立度；MoCA 为团队筛查记录 |
| 2 | 32 | 其余枚举字段（含 `residual_physical_signs` 数组） | `clinical_sp_dictionary.json` 词典短语（未知新枚举在 `--llm-mode auto` 下走 Drafter -> Gate A -> Verifier 自复核闭环） | 词典短语；`strategic_location = none` 哨兵省略 |

---

## 常用验证命令（在工作区根目录运行）

```powershell
# 一键生成 1 名分层患者（output/synthetic/ + output/translated/）
python -B profile_translator/tools/generate_profiles.py

# 检查词典是否完整覆盖生成器全部 Tier 2 取值且通过 Gate A
python -B profile_translator/translate.py --check-coverage

# 运行全部离线单元测试（零真实网络请求、零 API 费用）
python -B -m unittest discover -s profile_translator/tests -v
```
