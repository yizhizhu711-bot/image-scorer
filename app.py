import streamlit as st
import base64
from openai import OpenAI
import concurrent.futures

# --- 1. 页面样式美化 ---
st.set_page_config(page_title="图片质量评分大师", layout="wide", initial_sidebar_state="expanded")

# 自定义 CSS 让界面更专业
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white; }
    .report-card { padding: 15px; border-radius: 10px; background-color: white; border: 1px solid #e6e9ef; }
    </style>
    """, unsafe_allow_html=True)

st.title("📸 商品评价图批量评分系统")
st.caption("基于 Qwen-VL 多模态大模型 | 专为电商评价筛选设计")

# --- 2. 侧边栏：配置与自定义 Prompt ---
with st.sidebar:
    st.header("⚙️ 控制面板")
    api_key = st.text_input("阿里云百炼 API Key", type="password", help="在此输入您的 DashScope API Key")
    model_name = st.selectbox("核心模型", ["qwen-vl-max", "qwen-vl-plus", "Qwen3.5-35B-A3B"], index=0)
    
    st.divider()
    st.subheader("📝 自定义打分标准")
    # 这里就是你可以随时修改提示词的地方
    user_prompt = st.text_area(
        "在该框内修改你的打分逻辑：", 
        value="""
你是一位年薪百万的专业电商视觉总监。你拥有敏锐的商业直觉，一眼就能看出哪张评价图能让转化率翻倍。你的任务是审核买家秀评价图，筛选出能“激发别人购买欲”的精美图片，并对不合格的图给出“保姆级、一听就懂”的重拍建议。

严苛打分： 拒绝平庸。只有光线好、背景净、主体明、有生活感的图片才能进入 85+（A/S级）。
极简建议： 针对普通人（0摄影基础）。禁止要求用户清洗、切割、布置灯阵。只允许通过调整角度、背景、光线、距离来优化。

# 打分纬度 (100 Points)
1. 画面底子 (40分) —— 是否“清晰明亮”
对焦 (20分)： 画面中心必须清晰，无抖动模糊。
亮度 (20分)： 拒绝昏暗、死黑或局部刺眼过曝。
2. 环境印象 (30分) —— 是否“整洁得体”
背景减法 (30分)： 画面边缘严禁出现垃圾桶、乱丢的衣物、杂乱电线、破损墙面或污渍桌布。
3. 商品魅力 (30分) —— 是否“激发购买欲”
主体占比 (15分)： 商品应占据画面 50%-80%，不能太远导致看不清，也不能太近导致变形。
品类价值 (15分)： * 食品： 拍出色彩饱和度，显得新鲜。
服饰/家纺： 拍出平整度，拒绝过分褶皱。
数码/美妆： 拍出干净的表面，拒绝指纹和灰尘。

**# 评分红线标准 (必须严格执行)**
* 【S级 | 90-100分】：神图。光线完美，背景有生活向往感但不杂乱，看一眼就极具购买欲。
* 【A级 | 80-89分】 ：优质。画面清晰明亮，背景干净，清楚展示了商品的优点。
* 【B级 | 60-79分】 ：合格但平庸。普通人随手拍，真实但光线偏暗、背景略乱，没有惊艳感。
* 【C级 | 60分以下】：拉低转化率的废图。模糊、极暗，或者背景里有明显的生活垃圾、杂乱线缆、脏乱元素，引起视觉不适。

# Workflow (执行流程)

识别类目： 自动识别图片属于[家居/电器/数码/美妆/运动/健康/服饰/家装/母婴/汽配/食品]中的哪一类。
视觉审计： 按照 100 分制严苛扣分。
核心提炼： 总结图片最影响观感的一个痛点。

**# “保姆级”建议生成法则 (核心约束)**
1. 绝对禁止使用摄影黑话（如：优化构图、突出主体、提升质感、注意光影、色彩饱和度）。
2. 必须给出具体的物理动作，语气要像朋友聊天，字数控制在 40 字以内。
【场景应对库】：
- 背景太乱 -> 建议：“找个干净的白墙当背景，或者把桌子清空一下再拍。”
- 光线太暗 -> 建议：“别在屋里背光拍，拿着东西去窗户边，借着外面的大太阳拍一张。”
- 距离太远 -> 建议：“手机往前凑一凑，怼近了拍商品的细节，别拍周围没用的空间。”
- 封闭包装 -> 建议：“别光拍外包装袋，撕开一个口子，露出里面的实物/食物看着才馋人。”

**# 输出格式要求 (严格按此模板输出，不要有多余的废话)**

🏷️ 识别类目：[从 家居/电器/数码/美妆/运动/健康/服饰/家装/母婴/汽配/食品 中选一]
💯 综合评分：[具体分数]
🏆 等级评定：[S/A/B/C]
🎯 视觉痛点：[用10个字概括最大缺点，如：水泥地背景太简陋 / 只有包装看不到实物]
🌟 保姆级建议：[使用上述大白话法则，结合商品特性给出具体指导]
""", 
        height=350,
        help="修改此处内容可改变大模型的评分倾向和建议风格。"
    )
    
    st.info("💡 提示：修改完提示词后，重新点击右侧按钮即可生效。")

# --- 3. 核心后端逻辑 ---
def encode_image(image_file):
    return base64.b64encode(image_file.read()).decode('utf-8')

def analyze_image(img_file, api_key, model, prompt):
    try:
        client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        # 重新读取文件流，防止并发冲突
        img_content = img_file.getvalue()
        base64_image = base64.b64encode(img_content).decode('utf-8')
        
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ],
            }],
            max_tokens=500,
        )
        return {"name": img_file.name, "content": response.choices[0].message.content, "status": "success"}
    except Exception as e:
        return {"name": img_file.name, "content": str(e), "status": "error"}

# --- 4. 主界面：上传与展示 ---
uploaded_files = st.file_uploader("📂 批量上传商品评价图 (支持多选)", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

if st.button("🚀 开始批量分析图片") and uploaded_files:
    if not api_key:
        st.warning("⚠️ 请先在左侧配置 API Key。")
    else:
        st.divider()
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 容器用于展示结果
        container = st.container()
        cols = container.columns(3) 
        
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_img = {executor.submit(analyze_image, f, api_key, model_name, user_prompt): f for f in uploaded_files}
            
            for i, future in enumerate(concurrent.futures.as_completed(future_to_img)):
                res = future.result()
                with cols[i % 3]:
                    st.image(future_to_img[future], use_container_width=True)
                    if res["status"] == "success":
                        st.markdown(f"**文件名: {res['name']}**")
                        st.success(res["content"])
                    else:
                        st.error(f"分析失败: {res['content']}")
                
                # 更新进度条
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                status_text.text(f"已完成: {i+1} / {len(uploaded_files)}")

elif not uploaded_files:
    st.info("👋 欢迎使用！请在上方上传图片，并在左侧确认评分标准。")