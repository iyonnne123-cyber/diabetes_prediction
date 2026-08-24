import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "diabetes_model.joblib"


@st.cache_resource
def load_system(model_path: str = MODEL_PATH):
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["features"]


def main():
    st.title("🩺 Diabetes Risk Prediction System")
    st.write("Nhập thông tin chỉ số sức khỏe của bệnh nhân để dự đoán nguy cơ:")

    try:
        model, feature_columns = load_system()
    except Exception as e:
        st.error(f"Không thể tải mô hình: {e}")
        return

    # Tạo form giao diện 2 cột
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Tuổi (Age)", min_value=1, max_value=120, value=45)
        hypertension = st.selectbox(
            "Tăng huyết áp (Hypertension)", [0, 1], format_func=lambda x: "Có" if x == 1 else "Không"
        )
        heart_disease = st.selectbox(
            "Bệnh tim (Heart Disease)", [0, 1], format_func=lambda x: "Có" if x == 1 else "Không"
        )

    with col2:
        bmi = st.number_input("Chỉ số BMI", min_value=10.0, max_value=60.0, value=25.0)
        hba1c = st.number_input("Chỉ số HbA1c", min_value=3.0, max_value=15.0, value=5.5)
        glucose = st.number_input("Đường huyết (Blood Glucose)", min_value=50, max_value=300, value=100)

    # Xử lý dự đoán khi bấm nút
    if st.button("Dự đoán ngay", type="primary"):
        patient = {
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "bmi": bmi,
            "HbA1c_level": hba1c,
            "blood_glucose_level": glucose,
        }
        row = pd.DataFrame([{col: patient[col] for col in feature_columns}])
        pred = model.predict(row)[0]
        proba = model.predict_proba(row)[0][1]

        st.divider()
        st.subheader("Kết quả phân tích:")
        if pred == 1:
            st.error(f"⚠️ **Diabetic (risk flagged)** — Xác suất mắc bệnh: {proba:.2%}")
        else:
            st.success(f"✅ **Non-diabetic (low risk)** — Xác suất mắc bệnh: {proba:.2%}")


if __name__ == "__main__":
    main()
