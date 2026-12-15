# profile_translator v0.1.0

把 `synthetic_profile_generator` 生成的合成 PSCI 患者档案 JSON，转换为**每个患者独立一份、可直接替换进场景模板的干净 JSON 文件（`schema: "psci_patient_profile/1.0"`）**，让不同尺寸的 LLM（gpt-4o、DeepSeek-R1、Qwen3-8B/9B 等）都能读懂临床与功能边界并扮演标准化患者（SP）。

- **一患一档（严格每个患者一个独立 `.json` 文件）**：每个 `.json` 文件只存放**单个患者**的完整信息与即插即用替换块（`syn_0001.json`、`syn_0002.json`……），**绝不**把多个患者合并塞进同一个 JSON 文件或 `"cases"` 数组。

## 一键按患者生成干净 JSON 文件（`psci_patient_profile/1.0`，2026-12-15）

配置好 `OPENAI_API_KEY`（或在已有环境中配置 `OPENROUTER_API_KEY`）后，一条命令即可调用同级五层 DAG 生成器采样新患者、用双 LLM 模式补全九项个人叙述与患者个人意愿（`[Patient Agenda]`），并自动清理中间文件，在输出目录中为**每位患者单独产出一个干净的 `.json` 文件**：

```powershell
# 1. 在项目根目录创建 .env（或在终端环境变量中设置）：
#    OPENAI_API_KEY=your_openai_api_key_here
#    （可选：设置 OPENAI_MODEL=gpt-4o 指定 OpenAI 模型；也兼容 OPENROUTER_API_KEY）

# 2. 一键生成 1 个全新合成患者（默认写到 output/syn_0001.json；若已存在则自动加 seed 与时间戳后缀，绝不覆盖旧患者）
python -B profile_translator/tools/generate_profiles.py

# 3. 一键生成 3 个合成患者 -> 输出 3 个各自独立的患者 JSON 文件（syn_0001.json, syn_0002.json, syn_0003.json）
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 20261215 --out-dir output/batch_3

# 4. 配合五层 DAG 生成器进行条件采样（--where）或配额采样（--quota-file），每位患者依然各自输出一个干净的 .json 文件
python -B profile_translator/tools/generate_profiles.py --n 5 --where stroke.phase=chronic cognition.overall=major_vci --out-dir output/chronic_major_5

# 5. 离线模式测试（不调用 API，使用本地模板为每个患者生成独立的干净 JSON）
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 42 --persona-mode local --out-dir output/offline_3

# 6. 已有原始 Stage-1 档案（单例或目录）时，直接用 translate.py --patients-only 仅输出每位患者一个 <case>.json
python -B profile_translator/translate.py --input path/to/raw_profiles --persona-mode llm --agenda-mode llm --patients-only --output output/patients_clean
```

（兼容旧入口 `profile_translator/tools/generate_one_bundle.py`，行为与 `generate_profiles.py` 完全一致，同样严格为每位患者输出独立的 `.json` 文件。）

### 单患者 JSON 文件结构（`schema: "psci_patient_profile/1.0"`）

每个患者的 `.json` 文件仅描述该名患者（无 `"cases"` 数组），顶层固定包含以下 14 个清晰字段：

- `schema`: `"psci_patient_profile/1.0"`
- `translator_version`: 翻译器版本号（如 `"0.1.0"`）
- `created_at_utc`: UTC 生成时间戳
- `provider`: `"openai"` | `"openrouter"` | `"offline"`
- `profile_id`: 患者档案编号（如 `"SYN-0001"`）
- `case_key`: 文件名安全标识（如 `"syn_0001"`）
- `replacement`（与 Finalized Scenarios 完全对齐的即插即用 Markdown 替换块）：
  - `patient_section3_markdown`: 完整的 `# 3 Patient profile\n\n...` 文本块（含 Finalized Scenarios 导语、`3.1`–`3.3 (background for the role)`、`3.4`–`3.7 (patient only)`，以及当存在 `persona_instantiation` 日常习惯/锚点事件时的 `3.8 Personal routines, experiences and interaction style (patient only)`），可直接替换 `patient.txt` 中 `# 3 Patient profile` 至 `# 4 Patient rules` 之前的内容。
  - `patient_agenda_markdown`: 完整的 `[Patient Agenda]\n...` 文本块（0 条意愿时为空字符串 `""`），可直接替换 `patient.txt` 第 4 节末尾 `[Patient Agenda]` 至 `# 5 Session` 之前的内容。
  - `therapist_section3_markdown`: 完整的治疗师端 `# 3 Patient profile\n\n...` 文本块（治疗师导语 + 共享的 `3.1`–`3.3`），可直接替换 `therapist.txt` 中 `# 3 Patient profile` 至 `# 4 Therapist rules` 之前的内容。
  - `anchors`: 精确替换边界标记（`patient_section3`、`patient_agenda`、`therapist_section3` 的 `start_heading` 与 `before_heading`）。
  - `hashes`: `agenda_sha256`（与 `Finalized Scenarios/manifest.json` 计算口径完全一致）、`patient_section3_sha256`、`therapist_section3_sha256`。
- `patient_agenda`: `{"schema": "patient_agendas/1", "audience": "patient_only", "source": ..., "guidance": ..., "items": [...], "count": ..., "basis_sha256": ..., "agenda_sha256": ...}`
- `persona_patch`: 该患者的九项个人叙述补丁（`schema`、`id`、`basis_sha256`、`patch`）
- `section3`: 结构化 `section3/1` JSON（`intro`、`visibility`、`sections`）
- `translated_profile`: 完整的七板块英文译文 JSON
- `raw_profile`: 原始 Stage 1 七板块结构化 JSON
- `hashes`: 该患者各层内容与原文的完整 SHA-256 校验字典
- `completeness`: 该名患者自身的字段完整性与校验结果字典

#### 用单个患者 JSON 替换场景模板（Python 示例）

```python
import json
from pathlib import Path
from core.bundle import compute_finalized_manifest_hashes, splice_scenario_prompts

patient_doc = json.loads(Path("output/syn_0001.json").read_text(encoding="utf-8"))
patient_tpl = Path("scenario_template/patient.txt").read_text(encoding="utf-8")
therapist_tpl = Path("scenario_template/therapist.txt").read_text(encoding="utf-8")

new_patient_txt, new_therapist_txt = splice_scenario_prompts(
    patient_tpl, therapist_tpl, patient_doc["replacement"]
)
hashes = compute_finalized_manifest_hashes(new_patient_txt, new_therapist_txt)
```

> - 传 `--patients-only` 时，`--output` 目录下**只**生成 `<case>.json`（每位患者一个文件），不生成任何多余子目录、汇总文件或锁/断点残留。
> - 不传 `--patients-only` 的传统完整目录导出模式在保持原有 `translated_profiles/`、`section3/`、`persona_patches.json`、`patient_agendas.json` 等产物不变的同时，也会在 `<output>/patients/<case>.json` 下为每位患者各写一份独立的单患者 JSON。

### API 密钥与双后端兼容（OpenAI & OpenRouter）

`translate.py` 与 `tools/generate_profiles.py` 按以下顺序自动发现凭据（可通过 `--provider {auto,openai,openrouter}` 显式指定）：

1. 依次在环境变量、仓库根目录 `.env`、`profile_translator/.env`、`patient_simulator/.env` 中检查 **`OPENAI_API_KEY`**。检测到时自动请求 `https://api.openai.com/v1/chat/completions`（默认模型 `gpt-4o`，可通过环境变量/`.env` 中的 `OPENAI_MODEL` 或 `config.json` 的 `openai` 块覆盖），采用标准 OpenAI Strict Structured Outputs（`json_schema` + `strict: true`），不发送任何 OpenRouter 专属字段。
2. 未设置 `OPENAI_API_KEY` 时，按相同路径顺序检查 **`OPENROUTER_API_KEY`**，100% 保留原有 OpenRouter 模型、推理强度与路由配置。

---

**完整目录导出**（不带 `--patients-only`）包括按患者独立的 `patients/<case>.json`、译文 JSON、第 3 节 JSON、九项叙述补丁及患者专属的个人意愿。每例最多五条意愿，条数由档案内容决定。加 `--emit-instances` 会同时生成 `patient.txt`、`therapist.txt` 与 `manifest.json`，可被 `patient_simulator` 直接装载。

- 上游已核对 `synthetic_profile_generator` 2.0.1 的七板块 JSON、`engine/dag_sampler.py::FIELD_VALUES`、`engine/validators.py` 的体征常量和 `evidence_bank.yaml` 2.0.1。
- 下游契约：`patient_simulator/core/instances.py::load_instances`（manifest 版本字符串、`id` / `category` / `mode` / `max_rounds`、两个 SHA-256、`therapist.txt` 末尾唯一的 `[Opening utterance]` 单段）。
- 本模块只读上游与下游，不修改 `synthetic_profile_generator/`、`patient_simulator/`、`AGENTS.md`、`README.md`、`memory.md`。
- 词典初版短语由 Claude 根据生成器定义撰写，**尚未经临床专家审定**；`status` 为 `seed_v0.1.0`。

架构图：[architecture.svg](architecture.svg)

本仓库包含翻译器源码、配置、词典、场景和测试。运行下文的完整生成与测试流程时，请将仓库目录命名为 `profile_translator`，并将 `synthetic_profile_generator`（以及可选的 `patient_simulator`）放在同一工作区。

## 离线补空与 Patient Agenda（2026-12-15）

从工作区根目录运行。只用合成档案。每次选择新的输出目录。以下流程需要同级生成器及其依赖 PyYAML。

```powershell
# 从零生成 12 个分层病例，补缺并生成双角色提示
python -B profile_translator/tools/generate_and_translate.py --n 12 --seed 20261215 --persona-mode local --emit-instances --out-root Output/agenda_demo

# 已有合成档案时，直接指定单例、批次 JSON 或原始单例所在目录
python -B profile_translator/translate.py --input Output/agenda_demo/profiles --persona-mode local --emit-instances --output Output/agenda_second_export

# 复核后换场景。将两份 JSON 作为输入，保持同一患者的九项叙述与个人意愿
python -B profile_translator/translate.py --input Output/agenda_demo/profiles --patches Output/agenda_demo/translated/persona_patches.json --agendas Output/agenda_demo/translated/patient_agendas.json --scenario smart_goal_s5 --llm-mode off --emit-instances --output Output/agenda_smart
```

1. **生成器负责结构化档案。** 一键脚本先运行 `synthetic.py`，再交给 Translator。推荐从 Stage 1 开始，省略 `--with-persona`。单独使用生成器的 `--role-prompts-dir` 会走生成器自己的渲染器，跳过这里的补缺和个人意愿。
2. **Translator 只补九项叙述的空白。** `--persona-mode local` 先应用可选的 `--patches`，再用生成器的离线模板起草缺项，通过本模块的文本检查后导出。已有非空内容、临床数值和原始文件保持原样。既有主诉若含第一人称等不合规内容，查看 `completeness_report.json`。不要用模板生成的内容替换人工确认的叙述。局部补缺后仍需核对新旧叙述是否一致。
3. **个人意愿按档案内容确定条数。** 默认 `--agenda-mode local` 用[本地规则](core/agenda.py) 结合康复目标、担忧、日常活动、家人参与和已有偏好提炼 **0 到 5 条**。没有依据时保存 `items: []`，省略整段。患者可在谈话中自然流露这些意愿，也可完全不提。英文模板可能重复，特殊句式和指代需要复核。报告中的 `agenda_items` 记录意愿条数，`distinct_patient_agendas` 统计不同的意愿组合数。
4. **复核和复用。** 正式导出的 `patient_agendas.json` 可单独查看。要调整内容，可另存副本，只编辑对应病例的 `items` 英文列表，再用 `--agendas` 读入。按 ID 及包含九项叙述的原始档案 SHA-256 核对，换场景时保留同一份内容。用 `--no-agenda` 可复现旧版提示。缺项草稿不生成个人意愿，正式校验未过时不发布整批实例。
5. **可见性。** `[Patient Agenda]` 只出现在 `patient.txt` 第 4 节末尾，独立于通则和第 3 节。治疗师收不到该段。模拟器使用原始提示时请保留默认方法，工作台选 `direct_prompt`。会整体替换第 4 节的 `sp_guidance` 等方法也会移除个人意愿。

## 可选的 API 归纳

显式指定 `--agenda-mode llm` 后，程序先检查九项叙述和第 3 节，随后逐例调用配置中的 OpenAI 或 OpenRouter 起草模型。模型总结这个人希望保留、重新做到或担心失去的事，合并相近意愿，最多五条，不要求达到固定数量。每条为一行英文。输出超限、重复或格式错误时，按 `max_repair_rounds` 限次重试，仍不合格会阻止正式导出。

**仅限可外发的合成档案，会产生 API 费用。** 意愿请求包含九项合成叙述的正文，不附加病例编号、姓名字段、评分、场景、来源记录或其他字段。使用前请确认九项正文也不含个人标识和受限材料。只开启 `--persona-mode llm` 时，意愿仍在本地生成。

```powershell
# 先用生成器模板离线补缺，再用 API 归纳意愿。请使用新的输出目录
python -B profile_translator/tools/generate_and_translate.py --n 12 --seed 20261215 --persona-mode local --agenda-mode llm --emit-instances --out-root Output/agenda_api

# 原始档案已有补丁时，仅请求意愿归纳
python -B profile_translator/translate.py --input Output/agenda_demo/profiles --patches Output/agenda_demo/translated/persona_patches.json --agenda-mode llm --llm-mode auto --emit-instances --output Output/agenda_from_patches
```

意愿模型与叙述模型可独立启用。在线模式自动选择 `--llm-mode auto`，显式 `off` 会阻止模型请求。报告中的 `agenda_calls` 单独记录归纳调用次数，费用并入 `usage_summary.json`。运行中断时，在原命令末尾加 `--resume` 可复用已保存的意愿，空列表也会复用。跨场景请重放导出的 `--patches` 和 `--agendas`，再次请求模型可能产生不同结果。

## 在线生成与断点续跑（2026-12-13）

启动后，命令行逐例显示当前编号、模型、尝试次数、失败类型和保存状态。长请求每 15 秒提示一次。发生 HTTP 401、402 或 404 时，本批立即停止，修正凭据、额度或模型路由问题后再继续。模型响应结构不合法或文本校验失败时仍有有限次修复机会。

- **恢复范围**。一键脚本先核对已有的配额、种子和病例数。旧版只有原始档案时，从第 1 例开始翻译。新版有断点时复用已保存的个案文本，重新进行本地转换与检查。新的输出与原先的输入、补丁、模型或运行设置不匹配时会拒绝续跑。相同目录同一时刻仅允许一个在线任务。
- **逐例保存**。`checkpoint.json` 存放已补全的个案字段、校验摘要与调用统计，请保留原文件。可查看不含个案叙述的 `progress.json`，其中 `completed` 是已通过检查的 ID，`case_id` 指示当前病例，`usage` 汇总已经记录的调用。`--patients-only` 模式下若中途中断，断点同样保留在输出目录供 `--resume` 续跑；全部患者完成后会自动清理断点与锁文件，仅留下每位患者各自的 `<case>.json`。
- **直接用 Python**。已有断点时，在原 `translate.py` 命令末尾加 `--resume`，保持输入、输出目录和其他选项一致。若用 `tools/generate_and_translate.py`，还需要同一个 `--out-root`、样本数、种子和人群设置。直接运行 `translate.py --resume` 必须已有断点。

## 0. 2026-12-12 更新 · 九项个案文本验收

`translate.py`、Python 的 `run()` 与一键脚本 `tools/generate_profiles.py`、`tools/generate_and_translate.py` 都在正式导出前检查九个 0C 字段。输入为原始 Stage 1 合成档案，保留七个结构化板块与稳定病例 ID。已转换成英文的 `translated_profiles` 或模拟器 `datasets/patients` 不能当作原始输入。

| 选项 | 行为 |
|---|---|
| `--persona-mode check`（默认） | 先按 ID 应用可选的 `--patches`，再检查九项。缺项或冲突时阻止整批正式导出。 |
| `--persona-mode local` | 在本地补九项中的缺项，默认离线。另加 `--agenda-mode llm` 时联网归纳意愿。 |
| `--persona-mode llm --llm-mode auto` | 仅向配置的 OpenAI / OpenRouter 起草模型请求缺少的项。每个缺项病例合并成一次结构化请求，未通过校验最多再试 `max_repair_rounds` 次。会产生费用。 |
| `--persona-mode draft --llm-mode off` | 离线查看不完整档案，保留旧的空行省略规则。检查结果仍写入报告，草稿不生成正式补丁。 |

`--llm-mode` 控制术语翻译的联网策略。单独启用 `auto` 不会请求个性化叙述。显式 `off` 禁止模型补全。一键脚本 `generate_profiles.py` 默认使用双 LLM 模式（`--persona-mode llm --agenda-mode llm`），离线测试可传 `--persona-mode local`。原有 `--with-persona` 仍调用上游模板，模板可能产生空白性格项或第一人称主诉，正式流程会列出需要修改的字段。

### 输入与保护

- 九项以 `spec/field_routing.json` 中登记的 0C 字段为准。缺键、null、空字符串和纯空白均算缺项。可选称呼不计入。已有非空值逐字保留，遇到补丁冲突、非字符串、多行、占位值、内部编码、第一人称主诉或部分明显的照护与活动矛盾时报告问题，交由人工处理。
- 九项补缺请求仅含必要的合成结构化特征和目标字段名，不发送病例编号、姓名、原有个案文本、控制提示或来源记录。补部分字段时，模型看不到已有自由文本，须复核新旧内容的一致性。单独开启的意愿归纳请求会读取九项合成叙述。自动检查不构成临床验证，也不替代后续独立评审。
- `--patches` 接受 `acl_sp_manual_6_seeds/1.0` 的 `profiles` 列表。每项有 `id` 及 `patch`，使用扁平的完整字段路径。可提供部分键。导出的补丁另带 `basis_sha256`，重读时核对结构化输入，防止不同批次同一 ID 串用。旧补丁缺少此摘要时只能按 ID 核对。
- LLM 模式下，若补丁只覆盖部分待补病例，默认在调用前停止。请缩小输入范围。仅在确实要补完其余输入时加 `--include-unpatched`。没有提供补丁时，输入中的全部缺项病例均在请求范围内。
- 新建批次用独立输出目录。已有正式或部分补丁时，程序默认拒绝覆盖。未完成批次可用已有断点恢复。要复用请把之前的补丁作为 `--patches` 输入，另选 `--output`。只处理合成资料。

### 检查结果

完整目录导出模式下，`completeness_report.json` 按病例记录缺项、补丁来源、模型补全字段、失败原因和重试（`--patients-only` 模式下每位患者的完整性记录直接保存在各自 `<case>.json` 的 `completeness` 字段中）。检查实际 Section 3 中每项的文字、出现次数、章节和可见性，拦截未解决的枚举值和编码泄漏。成功时输出 `persona_patches.json`，可直接给模拟器的 `generate_instances.py --patches` 使用。个案文本不进入共享词典。

正式检查不通过时退出码为 2，不发布本批病例和实例。检查通过只表示技术条件满足，不能替代人工确认。历史架构图仅描述原有翻译模块。


## 1. 产物

| 产物 | 路径 | 内容 |
|---|---|---|
| **单患者干净 JSON（推荐 `--patients-only`）** | `<output>/<case>.json`（完整目录模式下为 `<output>/patients/<case>.json`） | **每位患者独立一个 JSON 文件**（`psci_patient_profile/1.0`），内含即插即用 `replacement` Markdown 块、个人意愿、叙述补丁、第 3 节结构化 JSON、英文译文 JSON 与原始 Stage-1 JSON |
| 病例译文 | `output/translated_profiles/<case>.translated.json` | 病例编号、分层、七个临床板块，以及可选的生活习惯、具体事件、心态和交往方式。旧输入中的审阅、生成和来源元数据会在转换前移除 |
| 第 3 节 JSON | `output/section3/<case>.section3.json` | 见下 |
| 个案文本 | `output/persona_patches.json` | 正式导出的九项叙述，可用 `--patches` 重放 |
| 患者个人意愿 | `output/patient_agendas.json` | 每例最多五条私有意愿，按 ID 和档案摘要绑定。报告含本地补缺数、意愿来源和段落 SHA-256 |
| B 角色实例（可选） | `output/instances/<instance_id>/patient.txt`、`therapist.txt` | `--emit-instances` 时生成，5 节结构 |
| B 清单（可选） | `output/instances/manifest.json` | `therapist_sha256`、`patient_sha256` 等 |

第 3 节 JSON 的结构：

```json
{
  "schema": "section3/1",
  "profile_id": "SYN-0001",
  "patient_reference": {"name": null, "preferred_name": null, "has_name": false, "refer_to_as": "the patient"},
  "intro": {"shared": "Sections 3.1 to 3.3 are ... record ...", "patient_only": "Sections 3.4 to 3.7 ... only to you."},
  "visibility": {"shared": ["3.1", "3.2", "3.3"], "patient_only": ["3.4", "3.5", "3.6", "3.7"], "rule": "..."},
  "sections": [
    {"id": "3.1", "title": "Basic information", "audience": "shared",
     "items": [{"label": "Identity", "text": "Case SYN-0001 (personal name not assigned)."}]}
  ]
}
```

每个 item 是一条 `- label: text` 条目，只包含显示标签与病例文本。患者提示词放 `intro.shared` + `intro.patient_only` 与 3.1-3.7。治疗师提示词只放 `intro.shared` 与 `audience == "shared"` 的 3.1-3.3。第 3 节 JSON 与 TXT 用同一套条目生成，测试逐行核对两者一致。角色提示还使用场景和可选的个人意愿，文件为 UTF-8、LF 换行。

### 角色可见性

| 小节 | 源板块 | patient.txt | therapist.txt |
|---|---|---|---|
| 3.1 Basic information | `1_basic_info` | 有 | 有 |
| 3.2 Stroke and course | `2_stroke_severity_course`（+ 合并症） | 有 | 有 |
| 3.3 Cognitive profile | `3_cognition` | 有 | 有 |
| 3.4 Impact on daily life | `4_daily_life_func` | 有 | 无 |
| 3.5 Associated problems | `5_emotion_associated` | 有 | 无 |
| 3.6 The patient's own view | **`7_self_perception`** | 有 | 无 |
| 3.7 Communication | **`6_communication`** | 有 | 无 |

第 3 节导语写明：3.1 至 3.3 是项目/临床团队的评估记录，患者本人未看过，量表分数未逐项向患者解释。

## 2. 四级字段分流（`spec/field_routing.json`，60 个叶节点）

| Tier | 数量 | 字段 | JSON | TXT |
|---|---|---|---|---|
| 0A | 11 | age, sex, ethnicity, education_years, language, married, living_with_family, living_with_helper, hypertension, hyperlipidaemia, diabetes | 原值、原生类型 | 3.1 轻量拼接；3.2 `Other health` 只列 `true` 的合并症，全 `false` 写 “No hypertension, hyperlipidaemia or diabetes recorded” |
| 0B | 5 | chronic_subphase, time_since_stroke_months, time_since_stroke_years, major_vci_pathway, salient_bottleneck_hints | 原值 | 病程 < 12 个月只写 months，>= 12 个月只写 years（四舍五入，不出现 `0.17 years`）；三个抽样控制键不写入提示词 |
| 0C | 9 | pre_stroke_work_and_roles, residual_physical_problems, mobility_and_social_change, who_helps_and_how, personality_or_behaviour_change, own_words_main_complaint, biggest_worry, rehab_goal, strategies_in_use | 正式导出前按第 0 节补全和检查 | 草稿可省略空行。3.6 四项全空时写一条边界说明 |
| 1 | 3 | nihss_score, mrs_current, moca_total | 确定性模板短语（短语内含原分值） | NIHSS 明确为急性发病入院时；mRS 0-5 标准定义（小写 m）；MoCA 为入组前筛查记录，患者不知道、不背诵 |
| 2 | 32 | 其余枚举字段（含 `residual_physical_signs` 数组） | 词典短语（数组逐项、长度不变） | 词典短语；`strategic_location = none` 为哨兵，JSON 保留 `none`，TXT 省略 |

### 前向兼容（上游以后加入 generated personal information）

- `1_basic_info.name` / `preferred_name` 已登记为 0C。存在时，# 1、3.1、# 5 和 `[Opening utterance]` 使用称呼；不存在时用 “the patient”，3.1 写 `Case SYN-XXXX (personal name not assigned)`，并明确禁止把病例编号当人名。
- 未登记的新字段：`int`、`float`、`bool`、`null` 与含空格的自然语言句子 `auto_passthrough`，渲染到所属板块 3.x 小节末尾（标签取键名）；`snake_case` 枚举码或其数组进入 Tier 2 词典与自复核流水线。
- 已登记 Tier 2 字段出现新取值，同样进入自复核流水线。

## 3. 词典与自复核闭环

`spec/clinical_sp_dictionary.json`：`entries[字段路径][原值] = {phrase, status, source, ...}`。初版 105 条，覆盖生成器全部 32 个 Tier 2 字段的全部非哨兵取值，每条都通过 Gate A。

每个已命中的枚举值无需 API 调用。未命中的枚举值按以下设置处理。

- `--llm-mode off` 指定严格离线。未知取值会报错，`--allow-unresolved` 可将其改为原值的中性表述。
- 如果没有指定 `--llm-mode`，沿用配置文件的选择。旧配置值 `on` 等同于 `auto`。命中词典的值仍在本地转换。
- `--llm-mode auto`：无人工阻塞的闭环
  1. **Drafter**（`drafter_model`）：输入字段路径、原值、`evidence_bank.yaml` 中该字段的 `kind` 与 `note`、同字段或同板块已有词条作风格参照，输出单行无主语、无性别短语。
  2. **Gate A**（`core/linter.py`）：单行、12-320 字符、无首尾引号；拦截 `he/she/his/her/him/himself/herself/mr/mrs/mdm/ms`、`always/every turn/in every reply/in every turn/constantly/must always/never speaks`、`[...]`、`*...*`、`Patient:`/`Therapist:` 前缀、第一二人称；阴性/正常取值不得出现 severe、marked、unable、dependent 等；dysarthria 短语必须写明措辞与语法完好且不得描述失语，aphasia 短语不得描述构音含糊。
  3. **Verifier**（`verifier_model`，temperature 0）：按 5 项标准审查，返回 `{verdict, issues, revised_phrase}`。
  4. Gate A 不通过或 Verifier 返回 `revise` 时自动修复，最多 `max_repair_rounds = 2` 轮；Verifier 的修订稿会再过 Gate A 与 Verifier。
  5. 通过后以临时文件和 `os.replace` 原子写回词典（`status: auto_verified`，附复核轨迹）。失败时不写入词典，草稿可保留中性占位表述，正式导出会拦截。

OpenAI 默认使用严格 `json_schema`（`strict: true`）。OpenRouter 下 MiniMax M4 使用 `json_object`，把字段约束放入消息中，由 Python 检查实际结构和字段内容；Qwen4-Max 保留严格 `json_schema`，两个模型都保留原有的推理强度与 `require_parameters` 选项。个案文本由起草模型生成并在本地校验，术语新词复核才使用复核模型。术语请求只含字段路径、枚举值、证据库定义和风格示例，不含整份 profile、姓名或自由文本；日志与异常不回显密钥或载荷。只用 Python 标准库；PyYAML 可选，未安装时用内置的逐行读取器取 `field`、`kind`、`note`。

**花费统计**在完整目录模式下保存在 `usage_summary.json` 中，终端最后一行始终打印 `[profile_translator] Total OpenAI/OpenRouter cost: $... USD | N API call(s), ... tokens`。某次调用没有返回 cost 时不按 0 计，会注明 “subtotal: cost reported for x/y calls”。个案补全和术语复核的调用费用合并计入，包含被拒绝的生成尝试。

## 4. 场景（仅 `--emit-instances` 用）

`spec/scenarios/check_in_general.json`（日常功能 check-in，10 轮）与 `smart_goal_s5.json`（Session 5 SMART 目标设定，12 轮，参照 `t17_smart_goal_s01`）。占位符：`{patient_ref}`、`{Patient_ref}`、`{patient_possessive}`、`{vocative}`。

## 5. 命令（在工作区根目录运行）

```powershell
# 一键生成 1 名患者（单个干净 JSON）
python -B profile_translator/tools/generate_profiles.py

# 一键生成 3 名患者（3 个各自独立的干净 JSON）
python -B profile_translator/tools/generate_profiles.py --n 3 --seed 20261215 --out-dir Output/patients_3

# 检查词典是否覆盖生成器全部 Tier 2 取值且通过 Gate A
python -B profile_translator/translate.py --check-coverage

# 运行全部单元测试
python -B -m unittest discover -s profile_translator/tests -v
```

底层 `ProfileTranslator.translate(profile)` 只负责词条与量表转换。调用 `translate.run()` 执行批次验收。`--check-coverage` 仅校验 Tier 2 词典覆盖率。

目录输入不递归。正式模式要求每个顶层 JSON 文件都是单个原始病例，或直接指定包含 `profiles` 数组的批量文件。多个输入可重复使用 `--input`。

## 6. 已知限制

- 词典 105 条初版与 Tier 1 模板措辞是 AI 撰写的草稿，需临床专家审定。
- 生成器遗留的极端临床组合会原样传到提示词中，本模块不纠正上游取值。
