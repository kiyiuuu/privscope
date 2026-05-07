"""LLM Prompt templates for privacy policy extraction and semantic alignment."""

# Module 1: Field extraction from privacy policy text
PRIVACY_FIELD_EXTRACTION_PROMPT = """你是一个隐私政策分析专家。请从以下小程序隐私政策文本中提取所有涉及个人信息收集的字段。

要求：
1. 以严格的JSON数组格式返回结果，不要包含任何解释性文字
2. 每个字段必须包含以下属性：
   - data_type: 收集的信息类型（如"手机号"、"设备标识"、"位置信息"）
   - purpose: 数据使用目的（如"账号认证"、"内容推荐"、"运营统计"）
   - scenario: 触发收集的典型场景（如"注册登录"、"绑定银行卡"、"使用导航功能"）
   - shared_with: 是否涉及第三方共享，如有请说明对象
   - storage_duration: 数据存储周期说明
3. 如果某个属性在文本中没有明确提及，填写"未说明"
4. 注意识别隐式表达，例如"便于服务交付"隐含收集目的

隐私政策文本：
{policy_text}

请输出JSON数组："""


# Module 4: Semantic field alignment between declared and actual fields
SEMANTIC_ALIGNMENT_PROMPT = """你是一个隐私合规分析专家。请对以下两组字段进行语义对齐分析。

声明字段集（隐私政策中声明的数据收集项）:
{declared_fields}

实际字段集（运行时实际捕获的请求参数）:
{actual_fields}

要求：
1. 识别两组字段之间的语义等价关系（考虑近义词、中英文对应、不同命名规范）
   例如："位置信息" 与 "GPS坐标"、"经纬度"、"location" 语义等价
   例如："手机号" 与 "电话号码"、"phone"、"mobile" 语义等价
   例如："设备标识" 与 "IMEI"、"设备ID"、"device_id" 语义等价
2. 以JSON对象格式返回，包含以下内容：
   - matches: 语义匹配对列表，每项格式 {{"declared": "声明字段名", "actual": "实际字段名", "confidence": 0.0~1.0}}
   - unmatched_declared: 在实际调用中未找到对应项的声明字段列表
   - unmatched_actual: 在隐私声明中未找到对应项的实际字段列表
3. confidence表示匹配置信度，0.8以上为高置信度匹配

请输出JSON："""


# Shorthand access
PROMPT_TEMPLATES = {
    "field_extraction": PRIVACY_FIELD_EXTRACTION_PROMPT,
    "semantic_alignment": SEMANTIC_ALIGNMENT_PROMPT,
}
