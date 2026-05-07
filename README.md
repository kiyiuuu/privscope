# PrivScope - 小程序隐私合规检测系统

基于UI自动化测试的小程序隐私合规检测系统，融合视觉识别、强化学习、网络抓包与LLM语义比对。

## 系统架构

```
.wxapkg / 截图
  │
  ├──► Module 1: 隐私政策提取 (多模态 → LLM → 结构化字段)
  │        输出: xxx_privacy_declaration.json
  │
  ├──► Module 2: UI自动化测试 (DINOv2 + GridPPO + ADB)
  │    └──► Module 3: 流量分析 (mitmproxy抓包)
  │             输出: xxx_actual_calls.json
  │
  └──────────────────────────────────────┤
                                         ▼
                              Module 4: 合规检测
                              (LLM语义对齐 + 集合运算)
                                         │
                                         ▼
                              violation_report.json
```

## 环境要求

- Windows 10/11
- Python 3.10+
- CUDA 11.8+ (推荐，CPU也可运行)
- GPU: RTX 4050 6GB 或更高
- Android设备 + ADB (进行真机测试时需要)
- Ollama (本地LLM) 或 OpenAI API Key

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 安装PaddleOCR (OCR模块)

```bash
pip install paddleocr paddlepaddle
```

### 3. 启动本地LLM (Ollama)

下载 [Ollama](https://ollama.com/)，然后：

```bash
ollama pull qwen2.5:0.5b
ollama serve
```

### 4. 生成训练数据

```bash
python prepare_data.py --output-dir data/train --num-images 200
```

### 5. 训练模型

```bash
# 训练UI组件检测器 (DINOv2, ~1.5GB显存)
python train_dino.py --data-dir data/train/ui_components --epochs 30 --batch-size 4

# 训练GridPPO智能体 (模拟环境, ~500MB显存)
python train_ppo.py --episodes 500
```

### 6. 运行完整检测

```bash
# 完整流程 (需要连接Android设备)
python main.py --mode full --app-name "测试小程序" --adb-serial <device_id>

# 仅提取隐私政策 (不需要设备)
python main.py --mode policy_only --policy-path data/train/privacy_policies/sample_policy.json

# 仅做合规比对 (使用已有JSON)
python main.py --mode compliance_only \
  --declared-file outputs/xxx_privacy_declaration.json \
  --actual-file outputs/xxx_actual_calls.json
```

## 模块详解

### Module 1: 多模态隐私政策提取

支持三种格式：

| 格式 | 处理方式 | 输入 |
|------|----------|------|
| JSON | 直接解析键值结构 | privacy.json文件 |
| HTML/富文本 | 抓取源码→清洗→提取正文 | WebView页面 |
| 图像 | PaddleOCR→文字识别→后处理 | 弹窗截图 |

LLM字段提取 (Prompt工程): 从文本中提取 `data_type`, `purpose`, `scenario`, `shared_with`, `storage_duration`。

### Module 2: UI自动化测试 (GridPPO)

**核心算法**: 基于WebRLED论文的网格化动作价值学习 + PPO策略优化。

**适配微信小程序的改进**:
- 状态编码: DINOv2截图嵌入 (替代HTML/DOM嵌入)
- 动作空间: 20×20网格 → ADB点击坐标
- 控件识别: DINOv2视觉检测 + OCR文字标签 (替代HTML启发式规则)
- 奖励模型: 好奇心驱动 (episodic + global novelty) + 隐私专项奖励
- 风险评分: `Risk = 0.35×文本敏感度 + 0.40×控件交互性 + 0.25×位置风险`

**正向奖励** (来自报告表3.3):
| 行为 | 奖励值 |
|------|--------|
| 首次识别新控件 | +15 |
| 交互高风险控件 (Risk≥80) | +50 |
| 检测到动态控件 | +20 |
| 触发隐私数据传输 | +100 |

**负向惩罚** (来自报告表3.4):
| 行为 | 惩罚值 |
|------|--------|
| 重复交互同一控件 | -5 |
| 控件状态异常 | -15 |
| OCR识别到错误提示 | -20 |

### Module 3: 网络流量分析

- mitmproxy中间人代理: 解密HTTPS流量
- 字段提取: 识别敏感字段 (手机号、位置、设备ID等)
- 三元组映射: 构建 "页面→控件→字段" 证据链

### Module 4: 合规检测

- LLM语义对齐: 处理 "位置信息"↔"GPS坐标" 等近义词
- 同义词映射表: 13类常见隐私字段的等价词库
- 集合运算:
  - `Actual_Set - Declared_Set` → 未声明收集 (违规)
  - `Declared_Set - Actual_Mapped` → 虚假声明
  - `Declared_Set ∩ Actual_Mapped` → 合规

## 模型选择 (适配6GB显存)

| 组件 | 模型 | 参数量 | 显存 |
|------|------|--------|------|
| UI检测 | DINOv2 ViT-S/14 | 21M | ~1GB |
| OCR | PaddleOCR Mobile | 4.6M | ~500MB |
| LLM | Qwen2.5-0.5B | 0.5B | ~2GB |
| RL网络 | 小型MLP | ~2M | ~500MB |
| 自编码器 | 小型CNN | ~1M | ~300MB |
| **总计峰值** | | | **~4-5GB** |

## 项目结构

```
privscope/
├── config/              # 全局配置 & Prompt模板
├── modules/
│   ├── policy_extractor/ # 模块1: 隐私政策提取
│   ├── ui_automation/    # 模块2: UI自动化测试
│   ├── traffic_analyzer/ # 模块3: 网络流量分析
│   └── compliance_checker/ # 模块4: 合规检测
├── data/                # 训练数据 & 测试样本
├── models/              # 保存的模型权重
├── outputs/             # 检测结果 & 报告
├── utils/               # 工具函数 & 日志
├── main.py              # 主入口
├── train_dino.py        # DINOv2微调脚本
├── train_ppo.py         # GridPPO训练脚本
├── prepare_data.py      # 数据生成脚本
└── requirements.txt
```

## 检测报告示例

```
==================================================
  隐私合规检测报告 - Compliance Report
==================================================
  声明字段数:       5
  实际采集字段数:   7
  匹配字段数:       4
  虚假声明数:       1
  未声明采集数:     3
  违规率:           33.33%
  合规状态:         不合规
--------------------------------------------------
  违规详情:
    [HIGH] undeclared_collection: 检测到3项未声明数据收集
      - query.lat
      - body.device_id
      - query.mac_address
==================================================
```

## 主要参考

1. 竞赛作品报告: PrivScope系统设计 (2025)
2. Gu et al., "Deep Reinforcement Learning for Automated Web GUI Testing" (WebRLED)
3. DINOv2: Self-Distillation with No Labels v2 (Meta AI, 2023)
4. PaddleOCR: 百度开源OCR引擎
