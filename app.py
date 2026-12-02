import os
import re
import pandas as pd
import streamlit as st
from ddgs import DDGS
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="秉致哥哥獨家消費者智慧購車推薦系統", page_icon="😨", layout="wide")


# --- 1. 載入 UCI 資料集並訓練決策樹模型 ---
@st.cache_resource
def load_and_train():
    cols = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
    sources = [
        "car.data",
        r"C:\Users\samue\Downloads\car+evaluation\car.data",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
    ]
    df_raw = None
    for src in sources:
        try:
            if src.startswith("http") or os.path.exists(src):
                df_raw = pd.read_csv(src, names=cols).dropna()
                break
        except Exception:
            continue

    if df_raw is None:
        st.error("找不到 car.data，請確認檔案已放在桌面或下載資料夾。")
        st.stop()

    mapping = {
        'buying': {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3},
        'maint': {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3},
        'doors': {'2': 0, '3': 1, '4': 2, '5more': 3},
        'persons': {'2': 0, '4': 1, 'more': 2},
        'lug_boot': {'small': 0, 'med': 1, 'big': 2},
        'safety': {'low': 0, 'med': 1, 'high': 2}
    }

    df_enc = df_raw.copy()
    for col, map_dict in mapping.items():
        df_enc[col] = df_enc[col].map(map_dict)
    df_enc = df_enc.dropna()

    X = df_enc.drop('class', axis=1)
    y = df_enc['class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    return model, mapping, df_raw, acc


model, mapping, df_raw, test_acc = load_and_train()

COL_LABELS = {
    'buying': {'low': '低 (70萬內)', 'med': '中 (70~120萬)', 'high': '高 (120~200萬)', 'vhigh': '極高 (200萬以上)'},
    'maint': {'low': '低 (Low)', 'med': '中 (Med)', 'high': '高 (High)', 'vhigh': '極高 (Very High)'},
    'doors': {'2': '2 門', '3': '3 門', '4': '4 門', '5more': '5 門或以上'},
    'persons': {'2': '2 人座', '4': '4 人座', 'more': '5 人座以上 (More)'},
    'lug_boot': {'small': '小 (Small)', 'med': '中 (Med)', 'big': '大 (Big)'},
    'safety': {'low': '低 (Low)', 'med': '中 (Med)', 'high': '高 (High)'}
}

TIER_NAMES = ["低 (70萬內)", "中 (70~120萬)", "高 (120~200萬)", "極高 (200萬以上)"]

BRANDS_PATTERN_LIST = [
    "Toyota", "Honda", "Mazda", "Nissan", "Hyundai", "Kia", "Ford",
    "Volkswagen", "VW", "Skoda", "Subaru", "Suzuki", "Mitsubishi",
    "MG", "Luxgen", "Lexus", "Volvo", "BMW", "Mercedes-Benz", "Benz",
    "Audi", "Tesla", "Peugeot", "Mini", "Porsche",
    "賓士", "保時捷", "奧迪", "凌志", "福斯", "馬自達", "豐田", "本田", "速霸陸"
]


# --- 2. 免費外部搜尋與車款推薦邏輯 ---
@st.cache_data(ttl=3600, show_spinner=False)
def web_search(query: str, max_results: int = 10) -> tuple[list[dict], str]:
    """透過 DuckDuckGo 進行免金鑰網頁搜尋（含快取與備援，回傳結果與狀態訊息）"""
    try:
        with DDGS() as ddgs:
            # 第一次嘗試：指定台灣繁中區域
            results = list(ddgs.text(query, region="tw-tzh", max_results=max_results))
            if results:
                return results, "ok"
            # 第二次嘗試：若指定區域無結果，放寬區域限制重試
            results_global = list(ddgs.text(query, max_results=max_results))
            if results_global:
                return results_global, "ok"
            return [], "搜尋引擎未回傳相關摘要"
    except Exception as e:
        return [], f"雲端 IP 暫時受限 ({type(e).__name__})"


def extract_price_info(text: str) -> tuple[str, int | None]:
    """從文字中萃取台灣車價（萬），回傳 (顯示字串, 對應級距 0~3)"""
    prices = [float(p) for p in re.findall(r'(\d{2,3}(?:\.\d+)?)\s*萬', text) if 40 <= float(p) <= 1500]
    if not prices:
        return "依車型編成而定（詳見來源）", None

    min_p, max_p = min(prices), max(prices)
    avg_p = sum(prices) / len(prices)

    if avg_p < 70:
        tier = 0
    elif avg_p <= 120:
        tier = 1
    elif avg_p <= 200:
        tier = 2
    else:
        tier = 3

    if abs(max_p - min_p) < 1:
        return f"約 {min_p:g} 萬", tier
    return f"約 {min_p:g}～{max_p:g} 萬", tier


def recommend_top5_cars(ideal_specs: dict, user_limits: dict) -> list[dict]:
    price_kw = {
        'low': '70萬以下',
        'med': '80萬 100萬',
        'high': '150萬 200萬',
        'vhigh': '250萬 300萬 豪華'
    }[ideal_specs['buying']]

    door_kw = '雙門 跑車' if user_limits['doors'] == 0 else ('四門 房車' if user_limits['doors'] == 2 else '休旅 掀背')
    query = f"台灣 {price_kw} {door_kw} 推薦 車款 售價"
    results, search_status = web_search(query, max_results=10)

    recommendations = []
    seen_models = set()

    brand_pattern = r'(' + '|'.join(BRANDS_PATTERN_LIST) + r')\s*([A-Za-z0-9\-\+]{2,15}(?:\s+[A-Za-z0-9\-]{1,10})?)'
    for r in results:
        text = f"{r.get('title', '')} {r.get('body', '')}"
        price_str, detected_tier = extract_price_info(text)
        matches = re.findall(brand_pattern, text, re.IGNORECASE)
        for brand, model_str in matches:
            model_clean = model_str.strip()
            if re.match(r'^20\d{2}$', model_clean):
                continue
            if brand.isascii():
                clean_brand = brand.upper() if len(brand) <= 3 else brand.capitalize()
            else:
                clean_brand = brand
            clean_name = f"{clean_brand} {model_clean}"
            key = clean_name.lower()
            if key not in seen_models:
                seen_models.add(key)
                tier_text = TIER_NAMES[detected_tier] if detected_tier is not None else "外部搜尋估算"
                if detected_tier is not None and detected_tier < user_limits["buying"]:
                    tier_text += "（低於設定預算）"
                recommendations.append({
                    "car": clean_name,
                    "price": price_str,
                    "tier": tier_text,
                    "source": "🌐 外部搜尋結果萃取",
                    "snippet": r.get('body', '')[:100] + "...",
                    "url": r.get('href', '')
                })
                if len(recommendations) >= 5:
                    return recommendations

    # 若外部搜尋無結果或受限，在畫面上顯示簡短狀態提示（不影響後續車庫補齊）
    if not recommendations and search_status != "ok":
        st.caption(f"ℹ️ 外部搜尋狀態：{search_status}，已自動由內建分級車庫提供精準匹配。")

    # （以下保留原本的 fallback_catalog 與篩選排序程式碼，完全不用動）
    fallback_catalog = [
        # --- buying = 0 (70萬內) ---
        {"car": "Kia Picanto", "price": "約 59.9～67.9 萬", "buying": 0, "maint": 0, "doors": 3, "persons": 1, "lug_boot": 0, "safety": 2, "note": "進口都會小車，配備同級少見完整主動安全輔助。"},
        {"car": "Toyota Yaris Cross", "price": "約 69.5～82 萬", "buying": 0, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 1, "safety": 2, "note": "入門跨界休旅，保養據點多且標配主動安全。"},
        {"car": "Hyundai Venue", "price": "約 73.9～81.9 萬", "buying": 0, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 0, "safety": 2, "note": "預算友善、車身靈活，高剛性車體與基礎主動安全完整。"},
        {"car": "Mazda2", "price": "約 78.9 萬", "buying": 0, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 0, "safety": 1, "note": "都會五門小車，好停車、稅金低，適合日常單人或雙人代步。"},

        # --- buying = 1 (70~120萬) ---
        {"car": "Toyota Corolla Cross", "price": "約 79.9～98.9 萬", "buying": 1, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 1, "safety": 2, "note": "台灣暢銷家用休旅，妥善率高、後座與行李箱均衡。"},
        {"car": "Honda HR-V", "price": "約 83.9～89.9 萬", "buying": 1, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 1, "safety": 2, "note": "空間變化機能強，全速域 Honda SENSING 輔助系統齊全。"},
        {"car": "Mazda3 四門版", "price": "約 86.8～101.8 萬", "buying": 1, "maint": 1, "doors": 2, "persons": 2, "lug_boot": 1, "safety": 2, "note": "日系質感四門房車，主被動安全配備齊全。"},
        {"car": "Ford Focus Wagon", "price": "約 89.9～105.9 萬", "buying": 1, "maint": 1, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "旅行車大後車廂容積，操控與 Co-Pilot360 安全評級出色。"},
        {"car": "Mazda CX-5", "price": "約 107.9～143 萬", "buying": 1, "maint": 1, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "日系進口質感與 IIHS 高安全評價，適合重視安全家庭。"},

        # --- buying = 2 (120~200萬) ---
        {"car": "Mazda MX-5", "price": "約 140～150 萬", "buying": 2, "maint": 1, "doors": 0, "persons": 0, "lug_boot": 0, "safety": 2, "note": "經典雙門雙座敞篷跑車，標配主動安全與極致操控。"},
        {"car": "Subaru BRZ / Toyota GR86", "price": "約 167～173 萬", "buying": 2, "maint": 1, "doors": 0, "persons": 1, "lug_boot": 0, "safety": 2, "note": "經典雙門四座後驅跑車，車身緊湊、純粹駕馭導向。"},
        {"car": "BMW 220i Coupe", "price": "約 199～206 萬", "buying": 2, "maint": 2, "doors": 0, "persons": 1, "lug_boot": 0, "safety": 2, "note": "德系雙門四座跑車，兼具個人風格與完整安全輔助。"},
        {"car": "Toyota RAV4", "price": "約 101～138 萬", "buying": 2, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "進口休旅主力，580L 大後廂且後續養車成本低。"},
        {"car": "Honda CR-V", "price": "約 105.9～127.9 萬", "buying": 2, "maint": 0, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "超大車室與後車廂載物空間，TNCAP 五星安全認證。"},
        {"car": "Skoda Octavia Combi", "price": "約 119.9～161.9 萬", "buying": 2, "maint": 1, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "歐系旅行車標竿，640L 超大行李箱與完整氣囊防護。"},

        # --- buying = 3 (200萬以上高階與跑車) ---
        {"car": "Audi A5 Coupe 45 TFSI", "price": "約 255 萬", "buying": 3, "maint": 2, "doors": 0, "persons": 1, "lug_boot": 1, "safety": 2, "note": "四驅雙門四座轎跑，流線外型與穩定操控兼備。"},
        {"car": "Mercedes-Benz CLE 200 Coupe", "price": "約 288 萬", "buying": 3, "maint": 2, "doors": 0, "persons": 1, "lug_boot": 1, "safety": 2, "note": "賓士新世代雙門四座轎跑，內裝豪華與主被動安全頂級。"},
        {"car": "BMW Z4 sDrive20i", "price": "約 289 萬", "buying": 3, "maint": 2, "doors": 0, "persons": 0, "lug_boot": 0, "safety": 2, "note": "德系雙門雙座電動軟頂敞篷跑車，兼具拉風與日常舒適。"},
        {"car": "BMW M240i xDrive Coupe", "price": "約 305 萬", "buying": 3, "maint": 2, "doors": 0, "persons": 1, "lug_boot": 0, "safety": 2, "note": "六缸四驅雙門四座性能跑車，動力強悍且安全科技滿配。"},
        {"car": "Porsche 718 Cayman", "price": "約 368～478 萬", "buying": 3, "maint": 3, "doors": 0, "persons": 0, "lug_boot": 0, "safety": 2, "note": "中置引擎雙門雙座純種跑車，操控與品牌指標。"},
        {"car": "Lexus LC 500", "price": "約 620 萬", "buying": 3, "maint": 3, "doors": 0, "persons": 1, "lug_boot": 0, "safety": 2, "note": "日系旗艦 V8 雙門 GT 跑車，工藝質感與妥善率頂級。"},
        {"car": "Lexus NX 200 / NX 350h", "price": "約 171～255 萬", "buying": 3, "maint": 2, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "豪華休旅高妥善率代表，主被動安全與保值性俱佳。"},
        {"car": "Volvo XC60", "price": "約 232～268 萬", "buying": 3, "maint": 2, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "北歐安全防護標竿，大空間適合重視家人安全的買家。"},
        {"car": "Mercedes-Benz GLC 300", "price": "約 311 萬", "buying": 3, "maint": 2, "doors": 3, "persons": 2, "lug_boot": 2, "safety": 2, "note": "豪華中型休旅主力，科技座艙與完整安全輔助系統。"},
        {"car": "Porsche Macan", "price": "約 318～385 萬", "buying": 3, "maint": 3, "doors": 3, "persons": 2, "lug_boot": 1, "safety": 2, "note": "豪華運動休旅，兼具跑車操控基因與日常實用性。"}
    ]

    min_acceptable_buying = max(0, user_limits["buying"] - 1)

    valid_fallbacks = []
    for item in fallback_catalog:
        if item["car"].lower() in seen_models:
            continue
        if (
            min_acceptable_buying <= item["buying"] <= user_limits["buying"] and
            item["maint"] <= user_limits["maint"] and
            item["doors"] >= user_limits["doors"] and
            item["persons"] >= user_limits["persons"] and
            item["lug_boot"] >= user_limits["lug_boot"] and
            item["safety"] >= user_limits["safety"]
        ):
            dist = (
                abs(item["buying"] - user_limits["buying"]) * 4 +
                abs(item["doors"] - user_limits["doors"]) * 3 +
                abs(item["persons"] - user_limits["persons"]) * 3 +
                abs(item["lug_boot"] - user_limits["lug_boot"])
            )
            valid_fallbacks.append((dist, item))

    valid_fallbacks.sort(key=lambda x: x[0])

    for _, item in valid_fallbacks:
        if len(recommendations) >= 5:
            break
        seen_models.add(item["car"].lower())
        tier_text = TIER_NAMES[item["buying"]]
        if item["buying"] < user_limits["buying"]:
            tier_text += "（低於設定預算）"
        recommendations.append({
            "car": item["car"],
            "price": item["price"],
            "tier": tier_text,
            "source": "📋 規格庫精準匹配",
            "snippet": item["note"],
            "url": ""
        })

    return recommendations[:5]


# --- 3. 側邊欄：消費者 6 項條件偏好 ---
with st.sidebar:
    st.header("👤 消費者 6 條件偏好")
    st.caption(f"決策樹模型測試準確率：{test_acc:.1%}")
    user_budget = st.selectbox("1. 目標購車預算區間", [0, 1, 2, 3], index=1, format_func=lambda x: TIER_NAMES[x])
    user_maint = st.selectbox("2. 保養費用承受度", [0, 1, 2, 3], index=1,
                              format_func=lambda x: ["低保養費", "中等保養費", "可接受高保養費", "不在意保養成本"][x])
    user_doors = st.selectbox("3. 偏好車門數量（最低）", [0, 1, 2, 3], index=2,
                              format_func=lambda x: ["2 門以上", "3 門以上", "4 門以上", "必須 5 門 (掀背/SUV)"][x])
    user_persons = st.selectbox("4. 偏好載客需求（最低）", [0, 1, 2], index=2,
                                format_func=lambda x: ["2 人座即可", "4 人座", "5 人座以上 (More)"][x])
    user_lug = st.selectbox("5. 後車廂空間需求（最低）", [0, 1, 2], index=1,
                            format_func=lambda x: ["小空間即可", "中等空間", "大空間 (500L+)"][x])
    user_safety = st.selectbox("6. 安全性最低底線", [0, 1, 2], index=2,
                               format_func=lambda x: ["無特別要求", "中等以上", "必須最高安全評級"][x])

user_limits = {
    "buying": user_budget,
    "maint": user_maint,
    "doors": user_doors,
    "persons": user_persons,
    "lug_boot": user_lug,
    "safety": user_safety
}

# --- 4. 主畫面：依 6 條件偏好推薦車款 ---
st.title("秉致哥哥獨家消費者智慧購車推薦系統")
st.write("依據左側設定的 6 項消費者條件，優先鎖定**最貼近您需求且 UCI 決策樹評估及格以上**的規格組合，再結合外部搜尋與車庫精選 **最多 5 台** 市售車款：")

if st.button("開始篩選並推薦車款（上限 5 台）", type="primary"):
    df_enc = df_raw.copy()
    for col, m in mapping.items():
        df_enc[col + '_num'] = df_enc[col].map(m)

    matched = df_enc[
        (df_enc['buying_num'] <= user_budget) &
        (df_enc['maint_num'] <= user_maint) &
        (df_enc['doors_num'] >= user_doors) &
        (df_enc['persons_num'] >= user_persons) &
        (df_enc['lug_boot_num'] >= user_lug) &
        (df_enc['safety_num'] >= user_safety) &
        (df_enc['class'].isin(['vgood', 'good', 'acc']))
    ].copy()

    if matched.empty:
        st.warning("目前的條件組合在 1,728 種組合中沒有及格車型（例如同時要求低預算＋高安全＋大空間），請適度放寬左側條件。")
    else:
        rank_order = {'vgood': 3, 'good': 2, 'acc': 1}
        matched['score'] = matched['class'].map(rank_order)

        matched['distance'] = (
            abs(matched['buying_num'] - user_budget) * 2 +
            abs(matched['doors_num'] - user_doors) +
            abs(matched['persons_num'] - user_persons) +
            abs(matched['lug_boot_num'] - user_lug) +
            abs(matched['safety_num'] - user_safety)
        )

        best_spec = matched.sort_values(['distance', 'score'], ascending=[True, False]).iloc[0].to_dict()

        st.subheader("1. 模型鎖定的最佳匹配規格基準")
        col_a, col_b, col_c = st.columns(3)
        col_a.write(f"- **價格級距**：{COL_LABELS['buying'][best_spec['buying']]}\n- **保養費用**：{COL_LABELS['maint'][best_spec['maint']]}")
        col_b.write(f"- **車門數量**：{COL_LABELS['doors'][best_spec['doors']]}\n- **載客量**：{COL_LABELS['persons'][best_spec['persons']]}")
        col_c.write(f"- **後車廂**：{COL_LABELS['lug_boot'][best_spec['lug_boot']]}\n- **安全評級**：{COL_LABELS['safety'][best_spec['safety']]}")

        if user_persons == 0:
            st.caption("💡 註：UCI 原始資料集將所有「2 人座」車型一律歸類為不符家庭實用性（unacc），因此模型基準自動對齊至最接近的「4 人座」；下方車款推薦已為您保留雙門雙座跑車選項。")

        with st.spinner("正在搜尋並比對符合條件的市售車款..."):
            top_cars = recommend_top5_cars(best_spec, user_limits)

        st.subheader(f"2. 精選推薦車款（共 {len(top_cars)} 台，上限 5 台）")
        if not top_cars:
            st.info("目前條件較為特殊，暫無完全匹配的市售車款建議，建議放寬預算或空間限制。")
        else:
            for idx, car_info in enumerate(top_cars, start=1):
                with st.container(border=True):
                    st.markdown(f"### {idx}. {car_info['car']}")
                    st.markdown(
                        f"💰 **參考售價：{car_info['price']}** &nbsp;|&nbsp; "
                        f"🏷️ **價位級距：{car_info['tier']}** &nbsp;|&nbsp; "
                        f"`{car_info['source']}`"
                    )
                    st.write(car_info['snippet'])
                    if car_info['url']:
                        st.markdown(f"[查看相關評測與規格來源]({car_info['url']})")
