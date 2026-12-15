# profile_translator v0.1.0

把 `synthetic_profile_generator` 生成的合成 PSCI 患者档案 JSON，转换为保留临床字段结构的译文 JSON、提示词第 3 节（Patient profile）结构化 JSON，以及**可直接替换进场景模板的单文件汇总 JSON（`psci_profile_bundle/1.0`）**，让不同尺寸的 LLM（gpt-4o、DeepSeek-R1、Qwen3-8B/9B 等）都能读懂临床与功能边界并扮演标准化患者（SP）。

## 一键生成单文件汇总 JSON（`psci_profile_bundle/1.0`，2026-12-15）

配置好 `OPENAI_API_KEY`（或在已有环境中配置 `OPENROUTER_API_KEY`）后，一条命令即可调用生成器采样新患者、用双 LLM 模式补全九项个人叙述与患者个人意愿（`[Patient Agenda]`），并自动清理中间文件，只输出**一个**整合好的 `.json` 文件：

```powershell
# 1. 在项目根目录创建 .env（或在终端环境变量中设置）：
#    OPENAI_API_KEY=your_openai_api_key_here
#    （可选：设置 OPENAI_MODEL=gpt-4o 指定 OpenAI 模型；也兼容 OPENROUTER_API_KEY）

# 2. 一键生成 1 个全新合成患者并输出单个汇总 JSON（默认写到 output/syn_0001_profile_bundle.json）
python -B profile_translator/tools/generate_one_bundle.py

# 指定随机种子与输出路径
python -B profile_translator/tools/generate_one_bundle.py --seed 20261215 --out output/patient_bundle.json

# 离线模式测试（不调用 API，使用本地模板生成单个汇总 JSON）
python -B profile_translator/tools/generate_one_bundle.py --seed 42 --persona-mode local --out output/offline_bundle.json

# 已有原始 Stage-1 档案时，直接用 translate.py 导出单文件 JSON
python -B profile_translator/translate.py --input path/to/raw.json --persona-mode llm --agenda-mode llm --single-json --bundle-out output/single_bundle.json
```

### 单文件 JSON 结构（`schema: "psci_profile_bundle/1.0"`）

无论是单病例（`--n 1`）还是多病例（`--n N`），顶层始终包含统一的 `cases` 数组供批处理脚本遍历；当 `profile_count == 1`（`single_profile == true`）时，还会把该病例的核心字段直接提升到顶层，方便场景替换脚本直接读取 `bundle["replacement"]`：

- `schema`: `"psci_profile_bundle/1.0"`
- `provider`: `"openai"` | `"openrouter"` | `"offline"`
- `profile_count` / `single_profile`: 病例数量与是否为单病例包
- `replacement`（单病例顶层 & `cases[i].replacement`，与 Finalized Scenarios 完全对齐的即插即用 Markdown 块）：
  - `patient_section3_markdown`: 完整的 `# 3 Patient profile\n\n...` 文本块（含 Finalized Scenarios 导语、`3.1`–`3.3 (background for the role)`、`3.4`–`3.7 (patient only)`，以及当存在 `persona_instantiation` 日常习惯/锚点事件时的 `3.8 Personal routines, experiences and interaction style (patient only)`），可直接替换 `patient.txt` 中 `# 3 Patient profile` 至 `# 4 Patient rules` 之前的内容。
  - `patient_agenda_markdown`: 完整的 `[Patient Agenda]\n...` 文本块（0 条意愿时为空字符串 `""`），可直接替换 `patient.txt` 第 4 节末尾 `[Patient Agenda]` 至 `# 5 Session` 之前的内容。
  - `therapist_section3_markdown`: 完整的治疗师端 `# 3 Patient profile\n\n...` 文本块（治疗师导语 + 共享的 `3.1`–`3.3`），可直接替换 `therapist.txt` 中 `# 3 Patient profile` 至 `# 4 Therapist rules` 之前的内容。
  - `anchors`: 精确替换边界标记（`patient_section3`、`patient_agenda`、`therapist_section3` 的 `start_heading` 与 `before_heading`）。
  - `hashes`: `agenda_sha256`（与 `Finalized Scenarios/manifest.json` 计算口径完全一致）、`patient_section3_sha256`、`therapist_section3_sha256`。
  - Python 辅助函数：`core.bundle.splice_scenario_prompts(patient_txt, therapist_txt, bundle["replacement"])` 可直接完成 `patient.txt` 与 `therapist.txt` 的无损替换，`core.bundle.compute_finalized_manifest_hashes(patient_txt, therapist_txt)` 可直接重算 `manifest.json` 所需的哈希。
- `patient_agenda`: `{"guidance": ..., "items": [...], "count": ..., "basis_sha256": ..., "agenda_sha256": ...}`
- `persona_patch`: 九项个人叙述补丁（`id`、`basis_sha256`、`patch`）
- `section3`: 结构化 `section3/1` JSON（`intro`、`visibility`、`sections`）
- `translated_profile`: 完整的七板块英文译文 JSON
- `raw_profile`: 原始 Stage 1 七板块结构化 JSON
- `completeness` & `usage`: 字段完整性校验报告与 API Token / 费用汇总
- `cases`: 每个病例一套完整的上述对象数组（`N=1` 与 `N>1` 结构一致）

> 默认目录导出模式（不加 `--single-json`）在保持原有 `translated_profiles/`、`section3/`、`persona_patches.json`、`patient_agendas.json` 等全部产物不变的同时，也会在 `--output` 下额外生成一份 `translated_bundle.json`（或通过 `--bundle-out <FILE.json>` 另存指定位置）。

### API 密钥与双后端兼容（OpenAI & OpenRouter）

`translate.py` 与 `tools/generate_one_bundle.py` 按以下顺序自动发现凭据（可通过 `--provider {auto,openai,openrouter}` 显式指定）：

1. 依次在环境变量、仓库根目录 `.env`、`profile_translator/.env`、`patient_simulator/.env` 中检查 **`OPENAI_API_KEY`**。检测到时自动请求 `https://api.openai.com/v1/chat/completions`（默认模型 `gpt-4o`，可通过环境变量/`.env` 中的 `OPENAI_MODEL` 或 `config.json` 的 `openai` 块覆盖），采用标准 OpenAI Strict Structured Outputs（`json_schema` + `strict: true`），不发送任何 OpenRouter 专属字段。
2. 未设置 `OPENAI_API_KEY` 时，按相同路径顺序检查 **`OPENROUTER_API_KEY`**，100% 保留原有 OpenRouter 模型、推理强度与路由配置。
3. 当同级生成器为公开版 `synthetic_profile_generator`（使用 `engine/demo_profiles.py`，不含 `evidence_bank.yaml`）时，`EvidenceBank` 与本地补缺模块均会自动优雅降级，仅依赖 Python 标准库即可运行。

---

**正式导出**包括译文 JSON、第 3 节 JSON、九项叙述补丁、患者专属的个人意愿及汇总 `translated_bundle.json`。每例最多五条意愿，条数由档案内容决定。加 `--emit-instances` 会同时生成 `patient.txt`、`therapist.txt` 与 `manifest.json`，可被 `patient_simulator` 直接装载。

- 上游已核对 `synthetic_profile_generator` 2.0.1 的七板块 JSON、`engine/dag_sampler.py::FIELD_VALUES`、`engine/validators.py` 的体征常量和 `evidence_bank.yaml` 2.0.1。
- 下游契约：`patient_simulator/core/instances.py::load_instances`（manifest 版本字符串、`id` / `category` / `mode` / `max_rounds`、两个 SHA-256、`therapist.txt` 末尾唯一的 `[Opening utterance]` 单段）。
- 本模块只读上游与下游，不修改 `synthetic_profile_generator/`、`patient_simulator/`、`AGENTS.md`、`README.md`、`memory.md`。
- 词典初版短语由 Claude 根据生成器定义撰写，**尚未经临床专家审定**；`status` 为 `seed_v0.1.0`。

架构图：[architecture.svg](architecture.svg)

本仓库包含翻译器源码、配置、词典、场景和测试。运行下文的完整生成与测试流程时，请将仓库目录命名为 `profile_translator`，并将 `synthetic_profile_generator` 和 `patient_simulator` 放在同一工作区。文中的 `Output/` 一键脚本与历史归档路径适用于原工作区。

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

1. **生成器负责结构化档案。** 一键脚本先运行 `synthetic.py`，再把 `profiles/` 交给 Translator。推荐从 Stage 1 开始，省略 `--with-persona`。单独使用生成器的 `--role-prompts-dir` 会走生成器自己的渲染器，跳过这里的补缺和个人意愿。
2. **Translator 只补九项叙述的空白。** `--persona-mode local` 先应用可选的 `--patches`，再用生成器的离线模板起草缺项，通过本模块的文本检查后导出。已有非空内容、临床数值和原始文件保持原样。既有主诉若含第一人称等不合规内容，查看 `completeness_report.json`。不要用模板生成的内容替换人工确认的叙述。局部补缺后仍需核对新旧叙述是否一致。
3. **个人意愿按档案内容确定条数。** 默认 `--agenda-mode local` 用[本地规则](core/agenda.py) 结合康复目标、担忧、日常活动、家人参与和已有偏好提炼 **0 到 5 条**。没有依据时保存 `items: []`，省略整段。患者可在谈话中自然流露这些意愿，也可完全不提。英文模板可能重复，特殊句式和指代需要复核。报告中的 `agenda_items` 记录意愿条数，`distinct_patient_agendas` 统计不同的意愿组合数。
4. **复核和复用。** 正式导出的 `patient_agendas.json` 可单独查看。要调整内容，可另存副本，只编辑对应病例的 `items` 英文列表，再用 `--agendas` 读入。按 ID 及包含九项叙述的原始档案 SHA-256 核对，换场景时保留同一份内容。用 `--no-agenda` 可复现旧版提示。缺项草稿不生成个人意愿，正式校验未过时不发布整批实例。
5. **可见性。** `[Patient Agenda]` 只出现在 `patient.txt` 第 4 节末尾，独立于通则和第 3 节。治疗师收不到该段。模拟器使用原始提示时请保留默认方法，工作台选 `direct_prompt`。会整体替换第 4 节的 `sp_guidance` 等方法也会移除个人意愿。

## 可选的 API 归纳

显式指定 `--agenda-mode llm` 后，程序先检查九项叙述和第 3 节，随后逐例调用配置中的 OpenRouter 起草模型。模型总结这个人希望保留、重新做到或担心失去的事，合并相近意愿，最多五条，不要求达到固定数量。每条为一行英文。输出超限、重复或格式错误时，按 `max_repair_rounds` 限次重试，仍不合格会阻止正式导出。

**仅限可外发的合成档案，会产生 API 费用。** 意愿请求包含九项合成叙述的正文，不附加病例编号、姓名字段、评分、场景、来源记录或其他字段。使用前请确认九项正文也不含个人标识和受限材料。只开启 `--persona-mode llm` 时，意愿仍在本地生成。

```powershell
# 先用生成器模板离线补缺，再用 API 归纳意愿。请使用新的输出目录
python -B profile_translator/tools/generate_and_translate.py --n 12 --seed 20261215 --persona-mode local --agenda-mode llm --emit-instances --out-root Output/agenda_api

# 原始档案已有补丁时，仅请求意愿归纳
python -B profile_translator/translate.py --input Output/agenda_demo/profiles --patches Output/agenda_demo/translated/persona_patches.json --agenda-mode llm --llm-mode auto --emit-instances --output Output/agenda_from_patches
```

意愿模型与叙述模型可独立启用。在线模式自动选择 `--llm-mode auto`，显式 `off` 会阻止模型请求。报告中的 `agenda_calls` 单独记录归纳调用次数，费用并入 `usage_summary.json`。运行中断时，在原命令末尾加 `--resume` 可复用已保存的意愿，空列表也会复用。跨场景请重放导出的 `--patches` 和 `--agendas`，再次请求模型可能产生不同结果。

## 在线生成与断点续跑（2026-12-13）

默认的 12 例在线脚本使用同级的合成档案生成器和本翻译器。OpenRouter 调用可能产生费用。新建批次只执行第一行。恢复既有批次只执行第二行，参数换成需要恢复的目录名。

```powershell
& ".\Output\profile_demo12_20261212\Run-12.ps1" -Online
& ".\Output\profile_demo12_20261212\Run-12.ps1" -Online -Resume online_1694748540_20261213_012404_995
```

启动后，命令行逐例显示当前编号、模型、尝试次数、失败类型和保存状态。长请求每 15 秒提示一次。发生 HTTP 401、402 或 404 时，本批立即停止，修正凭据、额度或模型路由问题后再继续。模型响应结构不合法或文本校验失败时仍有有限次修复机会。

- **恢复范围**。一键脚本先核对已有的配额、种子和病例数。旧版只有原始档案时，从第 1 例开始翻译。新版有断点时复用已保存的个案文本，重新进行本地转换与检查。新的输出与原先的输入、补丁、模型或运行设置不匹配时会拒绝续跑。相同目录同一时刻仅允许一个在线任务。
- **逐例保存**。`translated/checkpoint.json` 存放已补全的个案字段、校验摘要与调用统计，请保留原文件。可查看不含个案叙述的 `translated/progress.json`，其中 `completed` 是已通过检查的 ID，`case_id` 指示当前病例，`usage` 汇总已经记录的调用。突然断电或强制结束时，尚未保存的在途请求可能需要重新调用。旧版无日志的调用不计入本次费用统计。
- **整批验收**。通过后读取 `translated/persona_patches.json` 和 `translated/instances`。未通过时，部分补丁只供恢复和复查。脚本可区分失败病例及后续未处理病例。
- **直接用 Python**。已有断点时，在原 `translate.py` 命令末尾加 `--resume`，保持输入、输出目录和其他选项一致。若用 `tools/generate_and_translate.py`，还需要同一个 `--out-root`、样本数、种子和人群设置。直接运行 `translate.py --resume` 必须已有断点。

## 0. 2026-12-12 更新 · 九项个案文本验收

`translate.py`、Python 的 `run()` 与一键脚本 `tools/generate_and_translate.py` 都在正式导出前检查九个 0C 字段。输入为原始 Stage 1 合成档案，保留七个结构化板块与稳定病例 ID。已转换成英文的 `translated_profiles` 或模拟器 `datasets/patients` 不能当作原始输入。

| 选项 | 行为 |
|---|---|
| `--persona-mode check`（默认） | 先按 ID 应用可选的 `--patches`，再检查九项。缺项或冲突时阻止整批正式导出。 |
| `--persona-mode local` | 在本地补九项中的缺项，默认离线。另加 `--agenda-mode llm` 时联网归纳意愿。 |
| `--persona-mode llm --llm-mode auto` | 仅向配置的 OpenRouter 起草模型请求缺少的项。每个缺项病例合并成一次结构化请求，未通过校验最多再试 `max_repair_rounds` 次。会产生费用。 |
| `--persona-mode draft --llm-mode off` | 离线查看不完整档案，保留旧的空行省略规则。检查结果仍写入报告，草稿不生成正式补丁。 |

`--llm-mode` 控制术语翻译的联网策略。单独启用 `auto` 不会请求个性化叙述。显式 `off` 禁止模型补全。一键脚本默认离线，指定 `--persona-mode llm` 且省略 `--llm-mode` 时启用 `auto`。原有 `--with-persona` 仍调用上游模板，模板可能产生空白性格项或第一人称主诉，正式流程会列出需要修改的字段。

### 输入与保护

- 九项以 `spec/field_routing.json` 中登记的 0C 字段为准。缺键、null、空字符串和纯空白均算缺项。可选称呼不计入。已有非空值逐字保留，遇到补丁冲突、非字符串、多行、占位值、内部编码、第一人称主诉或部分明显的照护与活动矛盾时报告问题，交由人工处理。
- 九项补缺请求仅含必要的合成结构化特征和目标字段名，不发送病例编号、姓名、原有个案文本、控制提示或来源记录。补部分字段时，模型看不到已有自由文本，须复核新旧内容的一致性。单独开启的意愿归纳请求会读取九项合成叙述。自动检查不构成临床验证，也不替代后续独立评审。
- `--patches` 接受 `acl_sp_manual_6_seeds/1.0` 的 `profiles` 列表。每项有 `id` 及 `patch`，使用扁平的完整字段路径。可提供部分键。导出的补丁另带 `basis_sha256`，重读时核对结构化输入，防止不同批次同一 ID 串用。旧补丁缺少此摘要时只能按 ID 核对。
- LLM 模式下，若补丁只覆盖部分待补病例，默认在调用前停止。请缩小输入范围。仅在确实要补完其余输入时加 `--include-unpatched`。没有提供补丁时，输入中的全部缺项病例均在请求范围内。
- 新建批次用独立输出目录。已有正式或部分补丁时，程序默认拒绝覆盖。未完成批次可用已有断点恢复。要复用请把之前的补丁作为 `--patches` 输入，另选 `--output`。只处理合成资料。不要把原始 120 人目录当作开发集自动补全。

### 检查结果

`completeness_report.json` 按病例记录缺项、补丁来源、模型补全字段、失败原因和重试。检查实际 Section 3 中每项的文字、出现次数、章节和可见性，拦截未解决的枚举值和编码泄漏。成功时输出 `persona_patches.json`，可直接给模拟器的 `generate_instances.py --patches` 使用。个案文本不进入共享词典。

正式检查不通过时退出码为 2，保留检查报告及费用，不发布本批病例和实例。LLM 批次中已有通过检查的病例时，还会单独输出 `partial_persona_patches.json` 用于重试。输入格式或参数错误可能在生成报告前退出。检查通过只表示技术条件满足，不能替代人工确认。历史架构图仅描述原有翻译模块。


## 1. 产物

| 产物 | 路径 | 内容 |
|---|---|---|
| 病例译文 | `output/translated_profiles/<case>.translated.json` | 病例编号、分层、七个临床板块，以及可选的生活习惯、具体事件、心态和交往方式。旧输入中的审阅、生成和来源元数据会在转换前移除 |
| **第 3 节 JSON（默认）** | `output/section3/<case>.section3.json` | 见下 |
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

MiniMax M4 使用 `json_object`，把字段约束放入消息中，由 Python 检查实际结构和字段内容。Qwen4-Max 保留严格 `json_schema`，两个模型都保留原有的推理强度与 `require_parameters` 选项。个案文本由起草模型生成并在本地校验，术语新词复核才使用复核模型。密钥读取顺序：环境变量 `OPENROUTER_API_KEY`，再 `profile_translator/.env`，再 `patient_simulator/.env`。术语请求只含字段路径、枚举值、证据库定义和风格示例，不含整份 profile、姓名或自由文本；日志与异常不回显密钥或载荷。只用 Python 标准库；PyYAML 可选，未安装时用内置的逐行读取器取 `field`、`kind`、`note`。

**花费统计**保存在批次文件 `usage_summary.json` 中，包含病例数、API 调用次数、已报告费用的调用数、总费用及输入和输出 token 总数。终端最后一行打印 `[profile_translator] Total OpenRouter cost: $... USD | N API call(s), ... tokens`。某次调用没有返回 cost 时不按 0 计，会注明 “subtotal: cost reported for x/y calls”。个案补全和术语复核的调用费用合并计入，包含被拒绝的生成尝试。`tools/generate_and_translate.py` 结束时再打印一行 `TOTAL COST for this batch`，并写入 `run_summary.json`；生成器本地运行，不产生 API 费用。

模型在 `config.json` 的 `openrouter` 中配置（使用时可修改模型名）。

## 4. 场景（仅 `--emit-instances` 用）

`spec/scenarios/check_in_general.json`（日常功能 check-in，10 轮）与 `smart_goal_s5.json`（Session 5 SMART 目标设定，12 轮，参照 `t17_smart_goal_s01`）。占位符：`{patient_ref}`、`{Patient_ref}`、`{patient_possessive}`、`{vocative}`。

## 5. 命令（在工作区根目录运行）

从本地示例中取一个合成病例。第三个命令会调用真实模型，第四个命令使用它输出的补丁离线复用。

```powershell
$sample = (Get-ChildItem -LiteralPath .\synthetic_profile_generator\output\profile -Filter '*.json' | Sort-Object Name | Select-Object -First 1).FullName

# 先离线检查，九项为空时预期返回 2
python -B profile_translator/translate.py --input "$sample" --output Output/persona_check --llm-mode off

# 需要查看不完整的原始提示词时
python -B profile_translator/translate.py --input "$sample" --output Output/persona_draft --llm-mode off --persona-mode draft --emit-instances

# 联网生成一个合成病例的缺项，会产生费用
python -B profile_translator/translate.py --input "$sample" --output Output/persona_candidate --llm-mode auto --persona-mode llm

# 复核后按相同的原始输入重新生成实例
python -B profile_translator/translate.py --input "$sample" --output Output/persona_replay --llm-mode off --patches Output/persona_candidate/persona_patches.json --emit-instances

# 一键生成 12 个新的离线测试病例并保留不完整预览
python -B profile_translator/tools/generate_and_translate.py --n 12 --seed 2026121204 --persona-mode draft --out-root Output/persona_draft_12

# 检查词典是否覆盖生成器全部 Tier 2 取值且通过 Gate A
python -B profile_translator/translate.py --check-coverage

# 测试
python -B -m unittest discover -s profile_translator/tests -v

# 模拟器装载与预览（需先用 --emit-instances 生成实例）
python -B patient_simulator/run_dialogue.py --instances-dir profile_translator/output/instances --list-instances
python -B patient_simulator/run_dialogue.py --instances-dir profile_translator/output/instances --instance syn_0001 --dry-run
```

底层 `ProfileTranslator.translate(profile)` 只负责词条与量表转换。调用 `translate.run()` 执行批次验收。API 返回值中的 `ready` 和 `completeness_report.json` 对应。`--check-coverage` 仅校验 Tier 2 词典覆盖率。

目录输入不递归。正式模式要求每个顶层 JSON 文件都是单个原始病例，或直接指定包含 `profiles` 数组的批量文件。多个输入可重复使用 `--input`。

## 6. 已知限制

- 词典 105 条初版与 Tier 1 模板措辞是 AI 撰写的草稿，需临床专家审定。
- `--llm-mode auto` 的闭环只用 Mock Transport 离线测试过，未用真实 OpenRouter 调用验证；端点可用性和返回格式以实际运行结果为准。
- 生成器 v1.2 遗留的临床组合问题（例如首发轻度卒中 mRS 4）会原样传到提示词中，本模块不纠正上游取值。
- 旧草稿备份在 `_archive/pre_v0.1.0_rebuild_20261205_124146/`（含 `backup_manifest.json`，记录原相对路径与 SHA-256）；更早的设计稿在 `_archive/astra_design_20261205/`。
