
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import json

# Page setup
st.set_page_config(page_title="Financial Distress Analytics", layout="wide")
st.title("Financial Distress Analytics")
st.caption("Predicting severe stock price declines using financial ratios")

# Load data and trained model
df = pd.read_csv("dashboard_data.csv")
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")
threshold = joblib.load("threshold.pkl")

# Calculate predicted probabilities
df["Risk"] = model.predict_proba(scaler.transform(df[features]))[:, 1] * 100
df["Company"] = df["Company_Name"] + " (" + df["Company_ID"].astype(str) + ")"
df = df.set_index("Company").sort_index()

# Financial ratio names
names = ["Return on Assets", "EBIT / Assets", "Retained Earnings / Assets", "Liabilities / Assets", "Current Ratio", "Working Capital / Assets", "Cash Flow / Assets", "Asset Turnover"]

# Format financial ratios
def format_ratio(feature, value):
    if feature in ["Current_Ratio", "Asset_Turnover"]:
        return f"{value:.2f}x"
    return f"{value:.1%}"

# Create tabs
t1, t2, t3, t4, t5 = st.tabs(["Dashboard", "Company Comparison", "Model Results", "Methodology", "Source Code"])

# TAB 1: DASHBOARD
with t1:
    company = st.selectbox("Select Company", df.index)
    row = df.loc[company]
    st.write("Fiscal Year:", int(row["Fiscal_Year"]))

    left, right = st.columns([2, 3])

    with left:
        st.subheader("Estimated Decline Risk")

        fig = go.Figure(go.Indicator(mode="gauge+number", value=row["Risk"], number={"suffix": "%", "valueformat": ".1f"}, gauge={"axis": {"range": [0, 100]}, "steps": [{"range": [0, threshold*100], "color": "#22c55e"}, {"range": [threshold*100, 100], "color": "#ef4444"}], "bar": {"color": "#64748b"}}))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        if row["Risk"] >= threshold * 100:
            st.error("Above Risk Threshold")
        else:
            st.success("Below Risk Threshold")

        st.caption(f"Classification threshold: {threshold:.0%}")

    with right:
        st.subheader("Financial Ratios")
        cols = st.columns(4)

        for i, feature in enumerate(features):
            cols[i % 4].metric(names[i], format_ratio(feature, row[feature]))

    st.subheader("Risk Contribution Analysis")

    # Calculate each ratio's contribution to log-odds
    scaled = scaler.transform(df.loc[[company], features])[0]
    contributions = pd.DataFrame({"Ratio": names, "Contribution": scaled * model.coef_[0]})
    contributions["Positive"] = contributions["Contribution"] > 0

    fig = px.bar(contributions.sort_values("Contribution"), x="Contribution", y="Ratio", orientation="h", color="Positive", color_discrete_map={True: "#ef4444", False: "#22c55e"})
    fig.update_layout(showlegend=False, xaxis_title="Contribution to Log-Odds")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red increases estimated risk and green reduces it relative to training-average financial ratios.")

# TAB 2: COMPANY COMPARISON
with t2:
    st.header("Compare Companies")

    c1, c2 = st.columns(2)
    a = c1.selectbox("Company 1", df.index)
    b = c2.selectbox("Company 2", df.index, index=1)

    c1.metric("Estimated Risk", f"{df.loc[a, 'Risk']:.1f}%")
    c2.metric("Estimated Risk", f"{df.loc[b, 'Risk']:.1f}%")

    c1.caption(f"Fiscal Year: {df.loc[a, 'Fiscal_Year']}")
    c2.caption(f"Fiscal Year: {df.loc[b, 'Fiscal_Year']}")

    comparison = pd.DataFrame({
        "Financial Ratio": names,
        "Company 1": [format_ratio(f, df.loc[a, f]) for f in features],
        "Company 2": [format_ratio(f, df.loc[b, f]) for f in features]
    })

    st.dataframe(comparison, hide_index=True, use_container_width=True)

# TAB 3: MODEL RESULTS
with t3:
    st.header("Logistic Regression Results")

    metrics = {
        "Accuracy": "60.34%",
        "Precision": "49.73%",
        "Recall": "59.33%",
        "F1 Score": "0.5411",
        "ROC-AUC": "0.6307",
        "Baseline Accuracy": "60.59%"
    }

    cols = st.columns(3)

    for i, (name, value) in enumerate(metrics.items()):
        cols[i % 3].metric(name, value)

    st.write("Our model identifies 59.33% of actual severe declines, while the baseline identifies none. However, overall accuracy is slightly lower.")

    st.subheader("Regression Coefficients")

    coefficients = pd.DataFrame({"Ratio": names, "Coefficient": model.coef_[0]})
    coefficients["Positive"] = coefficients["Coefficient"] > 0

    fig = px.bar(coefficients.sort_values("Coefficient"), x="Coefficient", y="Ratio", orientation="h", color="Positive", color_discrete_map={True: "#ef4444", False: "#22c55e"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.caption("Coefficients represent changes in log-odds, not direct changes in probability.")

# TAB 4: METHODOLOGY
with t4:
    st.header("Research Methodology")

    st.markdown("""
    ### Research Objective
    Predict whether a company's stock price will decline by at least 40% over three years.

    ### Data Source
    WRDS Compustat North America annual financial data.

    ### Dataset
    - Original observations: 110,397
    - Cleaned observations: 50,376
    - Modeling observations: 28,792
    - Unique modeling companies: 5,525

    ### Model Development
    1. Clean financial statement data.
    2. Calculate eight financial ratios.
    3. Calculate split-adjusted three-year stock returns.
    4. Create the binary dependent variable.
    5. Train using 2015–2017 observations.
    6. Test using 2021 onward observations with known outcomes.
    7. Standardize ratios using training data.
    8. Train logistic regression.
    9. Select a 30% threshold using training F1 scores.
    10. Evaluate model performance.

    ### Limitations
    - Modest predictive ability.
    - Potential selection bias from missing future stock prices.
    - Possible multicollinearity and extreme ratios.
    - Financial statement reporting delays.
    - No separate validation dataset for threshold selection.
    - Returns exclude dividends.
    - Predicted probabilities have not been tested for calibration.
    - Some company financial information may be outdated.

    ### Conclusion
    Financial ratios contain some predictive information about severe stock price declines but are insufficient on their own for highly reliable predictions.
    """)

# TAB 5: SOURCE CODE
with t5:
    st.header("Source Code")

    # Display original Colab notebook code
    st.subheader("Data Preparation and Logistic Regression")

    filename = "final_AC420_Project (1).ipynb"

    with open(filename, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            st.code("".join(cell["source"]), language="python")

    with open(filename, "rb") as file:
        st.download_button("Download Colab Notebook", file.read(), file_name=filename)

    st.divider()

    # Display Streamlit dashboard deployment code
    st.subheader("Streamlit Dashboard and Deployment Code")

    with open("app.py", "r", encoding="utf-8") as file:
        dashboard_code = file.read()

    st.code(dashboard_code, language="python")
    st.download_button("Download Dashboard Code", dashboard_code, file_name="app.py")

st.divider()
st.caption("AC420 Research Project | WRDS Compustat | Logistic Regression")

# TAB 6: Code Source & Attribution
with t5:
    st.header("Code Source & Attribution")
        st.header("Research Methodology")

    st.markdown("""
    ### Code Sources, Libraries & Attribution 
    This application was built by combining open-source Python libraries, established financial formulas, logisitc regresion modeling, and Ai-assited coding and dashboard design 

    ###1. AI Assistance 
    -LLM Code Generation
        1.ChatGPT: Used to mock up the dashboard layout and provided recommendation on training and testing procedures
        2.Google Gemini: Used to debug code,improve code readability, and help to explain functionality of different code segments 

    ###2. Open-Source Libraries 
    -Compustat: Used to download historical financial statement and stock market data to train our model
    -NumPy: Used to perform calculation, handle missing or invalid values, and implement conditional logic to identify financial distress
    -Pandas: Used to clean, organize, and marge financial data, calculate finanical ratios, and prepare teh dataset for logsitic regression
    -Streamlit: Used to build an interactive web application that allow users to select a company and view its financial analysis
    -Sklearn: Used for logistic regression, standardization, and model evaluation
    
     ###3.Mathemathical & Financial References 
     -Logistic Regression: Calculates the probability of finanical distress 
     -Financial Ratio Formulas: Measure Liquity, leverage, profitability, and operating efficiency 
     -Percentage Change: Calculates historical stock price changes to determine financial distress
     -Classification metrics: Evaluates model performan using accuracy, precession, recall, F1 score, and ROC-AUC
     -Regression Coefficient Analysis: Determines how each financial ratio contributes to predicted finacial distress risk
     -Stock Split Adjustment: Use
    """)
