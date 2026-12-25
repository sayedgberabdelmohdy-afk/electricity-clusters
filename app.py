import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

NAMES = {
    0: "Steady all-day users",
    1: "Evening and night users",
    2: "Afternoon and evening peak users",
    3: "Weekday working-hours users",
}
ABOUT = {
    0: "Consumption rises in the morning and stays level until the evening, on weekdays and weekends.",
    1: "Flatter profile with relatively high night use and a peak around 20:00.",
    2: "Very low use at night and in the early morning, high from late morning to late evening.",
    3: "High use on weekdays during working hours and much lower use at weekends.",
}

st.set_page_config(page_title="Electricity usage shape", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def read_series(file):
    """Validate the uploaded CSV. Returns (series, warnings) or raises ValueError."""
    try:
        df = pd.read_csv(file)
    except Exception:
        raise ValueError("The file could not be read. Upload a comma-separated CSV file.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = {"timestamp", "load"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(sorted(missing))}. "
                         "The file needs 'timestamp' and 'load'.")
    warnings = []
    time = pd.to_datetime(df["timestamp"], errors="coerce")
    if time.isna().any():
        raise ValueError(f"{int(time.isna().sum())} timestamps are not valid dates.")
    load = pd.to_numeric(df["load"], errors="coerce")
    bad = int((load.isna() & df["load"].notna()).sum())
    if bad:
        raise ValueError(f"{bad} load values are not numbers.")
    s = pd.Series(load.values, index=pd.DatetimeIndex(time)).sort_index()
    if s.index.duplicated().any():
        raise ValueError("The file has repeated timestamps. Keep one reading per time.")
    if (s < 0).any():
        raise ValueError("Load cannot be negative.")
    if np.isinf(s).any():
        raise ValueError("Load contains infinite values.")
    if s.isna().any():
        share = s.isna().mean()
        if share > 0.05:
            raise ValueError(f"{share:.0%} of load values are empty. The limit is 5%.")
        warnings.append(f"{int(s.isna().sum())} empty readings were ignored.")
        s = s.dropna()
    if s.empty or s.index.normalize().nunique() < 28:
        raise ValueError("At least 28 days of readings are needed.")
    if s.index.to_series().diff().median() > pd.Timedelta(hours=1):
        raise ValueError("Readings must be hourly or more frequent.")
    for label, part in (("weekdays", s[s.index.dayofweek < 5]),
                        ("weekends", s[s.index.dayofweek >= 5])):
        if part.index.hour.nunique() < 24:
            raise ValueError(f"Every hour of the day must appear on {label}.")
    if (s == 0).mean() > 0.10:
        raise ValueError("More than 10% of readings are zero, so the profile is incomplete.")
    if s.nunique() < 10:
        warnings.append("The readings barely change, so the result may not be meaningful.")
    if s.index.normalize().nunique() < 300:
        warnings.append("The model was built on a full year. A shorter period may miss seasonal habits.")
    return s, warnings


def hours_chart(ax, values, label):
    ax.plot(range(48), values, label=label)


def day_axis(ax):
    ax.axvline(23.5, color="gray", lw=1)
    ax.set_xticks(range(0, 48, 4))
    ax.set_xticklabels([f"{h % 24:02d}:00" for h in range(0, 48, 4)])
    ax.set_xlabel("Weekday (left of the line), weekend (right)")
    ax.set_ylabel("Load relative to own average")


st.title("Electricity usage shape")
st.write("Find which usage group a customer belongs to, based on when they use power, not how much.")

try:
    model = load_model()
except Exception:
    st.error("model.joblib could not be loaded. Check that it is next to app.py "
             "and that the library versions match requirements.txt.")
    st.stop()

kmeans = model.named_steps["kmeans"]
centers = kmeans.cluster_centers_
tab_new, tab_groups = st.tabs(["Check a customer", "The four groups"])

with tab_new:
    file = st.file_uploader("CSV file with the columns timestamp and load (kW)", type="csv")
    if file is None:
        st.info("Upload a file to see the group. Try one of the sample_*.csv files.")
    else:
        try:
            series, warnings = read_series(file)
        except ValueError as error:
            st.error(str(error))
        else:
            for w in warnings:
                st.warning(w)
            data = series.to_frame("client")
            features = model.named_steps["features"].transform(data)
            x = features.values[0]
            cluster = int(model.predict(data)[0])
            dist = kmeans.transform(features)[0]
            own, second = np.argsort(dist)[:2]

            st.subheader(NAMES[cluster])
            st.write(ABOUT[cluster])
            st.table(pd.DataFrame({"Group": [NAMES[i] for i in range(4)],
                                   "Distance (lower is closer)": dist.round(2)}))
            st.caption("Distances are not probabilities.")
            if dist[own] / dist[second] > 0.9:
                st.warning(f"Borderline case: almost as close to '{NAMES[int(second)]}'.")

            fig, ax = plt.subplots(figsize=(12, 4))
            hours_chart(ax, x, "This customer")
            hours_chart(ax, centers[own], NAMES[int(own)])
            hours_chart(ax, centers[second], f"Next closest: {NAMES[int(second)]}")
            day_axis(ax)
            ax.legend()
            st.pyplot(fig)

            st.subheader("Why this group")
            st.write("Positive bars are hours that favor the chosen group over the next closest one.")
            support = (x - centers[second]) ** 2 - (x - centers[own]) ** 2
            fig, ax = plt.subplots(figsize=(12, 3))
            ax.bar(range(48), support, color=np.where(support > 0, "tab:green", "tab:red"))
            day_axis(ax)
            ax.set_ylabel("Support")
            st.pyplot(fig)

with tab_groups:
    for i in range(4):
        st.subheader(NAMES[i])
        st.write(ABOUT[i])
        fig, ax = plt.subplots(figsize=(12, 3))
        hours_chart(ax, centers[i], NAMES[i])
        day_axis(ax)
        ax.set_ylim(0, 2)
        st.pyplot(fig)
