
import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Student Behaviour Analytics",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Behaviour Analytics")
st.write(
    "Personalized Multimodal Anomaly Detection "
    "Using Academic and Emotional Patterns"
)

st.divider()

# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a page",
    ["Student Prediction", "Prediction History"]
)

if page == "Student Prediction":

    st.header("Enter Student Details")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            assignment_completion_pct = st.number_input(
                "Assignment Completion (%)", 0.0, 100.0, 80.0
            )
            previous_week_performance_score = st.number_input(
                "Previous Week Performance Score", 0.0, 100.0, 75.0
            )
            average_sleep_hours = st.number_input(
                "Average Sleep Hours", 0.0, 24.0, 7.0
            )
            attendance_pct = st.number_input(
                "Attendance (%)", 0.0, 100.0, 85.0
            )
            attendance_pct_weekly_change = st.number_input(
                "Weekly Attendance Change", -100.0, 100.0, 0.0
            )

        with col2:
            nonacademic_screen_time_hours = st.number_input(
                "Non-academic Screen Time (Hours)", 0.0, 24.0, 3.0
            )
            social_engagement_1to5 = st.number_input(
                "Social Engagement (1-5)", 1.0, 5.0, 3.0
            )
            energy_level_1to5_weekly_change = st.number_input(
                "Weekly Energy Level Change", -4.0, 4.0, 0.0
            )
            self_reported_mood_1to5 = st.number_input(
                "Mood (1-5)", 1.0, 5.0, 3.0
            )
            self_reported_stress_1to5 = st.number_input(
                "Stress (1-5)", 1.0, 5.0, 3.0
            )

        submitted = st.form_submit_button("Predict Student Behaviour")

    if submitted:

        input_data = {
            "assignment_completion_pct": assignment_completion_pct,
            "previous_week_performance_score": previous_week_performance_score,
            "average_sleep_hours": average_sleep_hours,
            "attendance_pct": attendance_pct,
            "attendance_pct_weekly_change": attendance_pct_weekly_change,
            "nonacademic_screen_time_hours": nonacademic_screen_time_hours,
            "social_engagement_1to5": social_engagement_1to5,
            "energy_level_1to5_weekly_change": energy_level_1to5_weekly_change,
            "self_reported_mood_1to5": self_reported_mood_1to5,
            "self_reported_stress_1to5": self_reported_stress_1to5
        }

        try:
            response = requests.post(
                "http://127.0.0.1:5000/predict",
                json=input_data,
                timeout=10
            )

            if response.status_code == 200:

                result = response.json()

                # Save prediction in session history
                history_entry = {
                    **input_data,
                    "Ridge Predicted Score": result["ridge_predicted_score"],
                    "KNN Predicted Score": result["knn_predicted_score"],
                    "Naive Bayes": (
                        "Anomaly" if result["naive_bayes_anomaly"] == 1
                        else "Normal"
                    ),
                    "Isolation Forest": (
                        "Anomaly" if result["isolation_forest_anomaly"] == 1
                        else "Normal"
                    )
                }

                st.session_state.prediction_history.append(history_entry)

                st.success("Prediction completed successfully!")

                st.subheader("Academic Performance Prediction")

                c1, c2 = st.columns(2)
                c1.metric(
                    "Ridge Regression",
                    f'{result["ridge_predicted_score"]:.2f}'
                )
                c2.metric(
                    "KNN Regression",
                    f'{result["knn_predicted_score"]:.2f}'
                )

                st.subheader("Academic Performance Comparison")

                performance_data = pd.DataFrame({
                    "Model": ["Ridge Regression", "KNN Regression"],
                    "Predicted Score": [
                        result["ridge_predicted_score"],
                        result["knn_predicted_score"]
                    ]
                })

                st.bar_chart(
                    performance_data.set_index("Model")
                )

                st.subheader("Anomaly Detection Results")

                c1, c2 = st.columns(2)

                if result["naive_bayes_anomaly"] == 1:
                    c1.error("Naive Bayes: Anomaly Detected")
                else:
                    c1.success("Naive Bayes: Normal")

                if result["isolation_forest_anomaly"] == 1:
                    c2.error("Isolation Forest: Anomaly Detected")
                else:
                    c2.success("Isolation Forest: Normal")

                st.info(
                    "These predictions are indicators for further support, "
                    "not diagnoses of a student's emotional or mental health."
                )

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to Flask API. "
                "Please start the backend first."
            )
        except requests.exceptions.RequestException as error:
            st.error(f"Request failed: {error}")



elif page == "Prediction History":

    st.header("📊 Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.write(f"Total predictions: {len(history_df)}")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.subheader("Predicted Score Comparison")

        chart_data = history_df[
            ["Ridge Predicted Score", "KNN Predicted Score"]
        ]

        st.line_chart(chart_data)

        # Download prediction history
        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Prediction History (CSV)",
            data=csv_data,
            file_name="student_prediction_history.csv",
            mime="text/csv"
        )

        # Clear history
        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info(
            "No prediction history available. "
            "Make a student prediction first."
        )
