import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st
from xgboost import XGBRegressor

st.set_page_config(
    page_title="نظام التسعير الديناميكي | Dynamic Pricing",
    layout="wide",
)

st.title("نظام توصية التسعير الديناميكي (Dynamic Pricing System)")
st.caption("نموذج XGBoost للتنبؤ بالطلب اليومي واقتراح السعر الأمثل لتعظيم الإيراد")


@st.cache_resource
def load_and_train_model():
  df = pd.read_csv("cleaned_sales_data.csv")

  daily_df = (
      df.groupby(["Category", "Date", "month", "is_weekend"], as_index=False)
      .agg(
          avg_price=("unit_price", "mean"),
          total_qty=("Qty", "sum"),
          orders_count=("Order ID", "count"),
      )
  )

  valid_categories = daily_df["Category"].value_counts()
  valid_categories = valid_categories[valid_categories >= 20].index
  daily_df = daily_df[daily_df["Category"].isin(valid_categories)].copy()

  daily_df["Category"] = daily_df["Category"].astype("category")
  cat_mapping = dict(enumerate(daily_df["Category"].cat.categories))
  reverse_cat_mapping = {v: k for k, v in cat_mapping.items()}
  daily_df["category_code"] = daily_df["Category"].cat.codes

  features = ["avg_price", "month", "is_weekend", "category_code"]
  X = daily_df[features]
  y = daily_df["total_qty"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  model = XGBRegressor(
      n_estimators=200,
      learning_rate=0.05,
      max_depth=5,
      random_state=42,
  )
  model.fit(X_train, y_train)

  preds = model.predict(X_test)
  mae = mean_absolute_error(y_test, preds)
  r2 = r2_score(y_test, preds)

  # حساب متوسط سعر تاريخي تقريبي لكل فئة كقيمة افتراضية مريحة
  default_prices = (
      daily_df.groupby("Category", observed=False)["avg_price"].mean().to_dict()
  )

  return model, reverse_cat_mapping, sorted(list(reverse_cat_mapping.keys())), mae, r2, default_prices


model, reverse_cat_mapping, categories, mae, r2, default_prices = load_and_train_model()

# مؤشرات أداء النموذج في الشريط الجانبي
st.sidebar.header("أداء النموذج (Evaluation)")
st.sidebar.metric("R² Score", f"{r2:.4f}")
st.sidebar.metric("MAE (متوسط الخطأ)", f"{mae:.2f}")

# مدخلات المستخدم
col1, col2, col3, col4 = st.columns(4)

with col1:
  selected_cat = st.selectbox("اختر الفئة (Category)", categories)

default_p = float(default_prices.get(selected_cat, 600.0))
default_p = max(50.0, min(5000.0, round(default_p, 2)))

with col2:
  current_price = st.number_input(
      "السعر الحالي (Current Price)",
      min_value=50.0,
      max_value=5000.0,
      value=default_p,
      step=10.0,
  )

with col3:
  month = st.selectbox("الشهر (Month)", list(range(1, 13)), index=4)

with col4:
  is_weekend = st.selectbox(
      "نهاية الأسبوع؟",
      options=[0, 1],
      index=1,
      format_func=lambda x: "نعم (1)" if x == 1 else "لا (0)",
  )

if st.button("حساب السعر المقترح وعرض المنحنى", type="primary"):
  cat_code = reverse_cat_mapping[selected_cat]
  candidate_prices = np.linspace(current_price * 0.85, current_price * 1.15, 25)

  pred_qtys = []
  expected_revenues = []

  for p in candidate_prices:
    row = pd.DataFrame(
        [{
            "avg_price": p,
            "month": month,
            "is_weekend": is_weekend,
            "category_code": cat_code,
        }]
    )
    qty = max(0.0, float(model.predict(row)[0]))
    pred_qtys.append(qty)
    expected_revenues.append(p * qty)

  best_idx = int(np.argmax(expected_revenues))
  best_price = float(candidate_prices[best_idx])
  best_qty = float(pred_qtys[best_idx])
  best_rev = float(expected_revenues[best_idx])

  # بطاقات النتائج
  m1, m2, m3 = st.columns(3)
  m1.metric(
      "السعر المقترح (Recommended Price)",
      f"{best_price:.2f}",
      f"{best_price - current_price:+.2f}",
  )
  m2.metric("الكمية المتوقعة (Predicted Qty)", f"{best_qty:.2f}")
  m3.metric("الإيراد المتوقع (Expected Revenue)", f"{best_rev:,.2f}")

  # رسم المنحنى التفاعلي
  fig, ax1 = plt.subplots(figsize=(9, 4.5))

  ax1.plot(
      candidate_prices,
      pred_qtys,
      marker="o",
      linewidth=2,
      label="Predicted Qty",
  )
  ax1.set_xlabel("Price")
  ax1.set_ylabel("Predicted Quantity")
  ax1.tick_params(axis="y")

  ax2 = ax1.twinx()
  ax2.plot(
      candidate_prices,
      expected_revenues,
      marker="s",
      linewidth=2,
      linestyle="--",
      color="green",
      label="Expected Revenue",
  )
  ax2.set_ylabel("Expected Revenue", color="green")
  ax2.tick_params(axis="y", labelcolor="green")

  ax1.axvline(
      current_price,
      color="gray",
      linestyle=":",
      linewidth=1.5,
      label=f"Current Price ({current_price:.2f})",
  )
  ax2.scatter(
      [best_price],
      [best_rev],
      color="red",
      zorder=5,
      s=80,
      label=f"Optimal Price ({best_price:.2f})",
  )

  plt.title(f"Price vs. Demand & Expected Revenue — {selected_cat}")
  fig.tight_layout()

  lines_1, labels_1 = ax1.get_legend_handles_labels()
  lines_2, labels_2 = ax2.get_legend_handles_labels()
  ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")

  st.pyplot(fig)
  plt.close(fig)

# عرض جدول التوصيات المحفوظ إذا كان موجوداً
st.divider()
st.subheader("جدول التوصيات المحفوظ مسبقاً (pricing_recommendations.csv)")
try:
  rec_table = pd.read_csv("pricing_recommendations.csv")
  st.dataframe(rec_table, width="stretch")
except FileNotFoundError:
  st.info("لم يتم العثور على ملف pricing_recommendations.csv بعد.")