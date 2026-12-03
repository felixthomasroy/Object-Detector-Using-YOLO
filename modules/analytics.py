
import streamlit as st
import pandas as pd
import plotly.express as px


COLORS = [
    "#2563EB",
    "#7C3AED",
    "#14B8A6",
    "#F59E0B",
    "#EC4899",
    "#10B981",
    "#6366F1",
    "#F97316"
]


def metric_card(label, value, background, color):

    st.markdown(
        f"""
<div style="background:{background};
padding:22px;
border-radius:15px;
min-height:120px;
margin-bottom:12px;">
<div style="color:{color};font-size:13px;font-weight:600;">
{label}
</div>
<div style="color:{color};font-size:30px;font-weight:800;margin-top:8px;">
{value}
</div>
</div>
""",
        unsafe_allow_html=True
    )


def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#334155"
        ),
        margin=dict(
            l=25,
            r=25,
            t=55,
            b=25
        ),
        title_font=dict(
            size=18,
            color="#172554"
        )
    )

    return fig


def analytics_page():

    result = st.session_state.get("latest_result")

    if result is None:

        st.info(
            "Run image, video or webcam detection "
            "to generate your analytics dashboard."
        )

        return

    detections = result["detections"]

    df = pd.DataFrame(detections)

    total = len(df)

    unique_classes = (
        df["Object"].nunique()
        if total else 0
    )

    avg_confidence = (
        df["Confidence"].mean() * 100
        if total else 0
    )

    st.caption(
        f"Latest analysis: {result['mode']} Detection"
    )

    if result["mode"] == "Video":

        st.info(
            "Video counts include repeated detections "
            "across frames, not unique tracked objects."
        )

    # ==========================================
    # KPI CARDS
    # ==========================================

    a, b, c, d = st.columns(4)

    with a:

        metric_card(
            "Total Detections",
            total,
            "#DBEAFE",
            "#1D4ED8"
        )

    with b:

        metric_card(
            "Unique Classes",
            unique_classes,
            "#EDE9FE",
            "#6D28D9"
        )

    with c:

        metric_card(
            "Average Confidence",
            f"{avg_confidence:.1f}%",
            "#D1FAE5",
            "#047857"
        )

    with d:

        if result["fps"] is not None:

            metric_card(
                "Processing FPS",
                f"{result['fps']:.1f}",
                "#FFEDD5",
                "#C2410C"
            )

        else:

            metric_card(
                "Processing Time",
                f"{result['elapsed']:.2f}s",
                "#FFEDD5",
                "#C2410C"
            )

    # ==========================================
    # CHARTS
    # ==========================================

    if not df.empty:

        counts = (
            df["Object"]
            .value_counts()
            .rename_axis("Object")
            .reset_index(name="Count")
        )

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                fig = px.bar(
                    counts,
                    x="Object",
                    y="Count",
                    color="Object",
                    text_auto=True,
                    title="Object Distribution",
                    color_discrete_sequence=COLORS
                )

                fig.update_layout(
                    showlegend=False
                )

                fig.update_traces(
                    marker_line_width=0
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

        with right:

            with st.container(border=True):

                fig = px.pie(
                    counts,
                    names="Object",
                    values="Count",
                    hole=0.60,
                    title="Class Distribution",
                    color_discrete_sequence=COLORS
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent"
                )

                fig.add_annotation(
                    text=f"<b>{total}</b><br>Detections",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(
                        size=17,
                        color="#172554"
                    )
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

        # ==========================================
        # CONFIDENCE ANALYSIS
        # ==========================================

        with st.container(border=True):

            st.markdown("### Confidence Analysis")

            high = int(
                (df["Confidence"] >= 0.75).sum()
            )

            medium = int(
                (
                    (df["Confidence"] >= 0.50) &
                    (df["Confidence"] < 0.75)
                ).sum()
            )

            low = int(
                (df["Confidence"] < 0.50).sum()
            )

            a, b, c = st.columns(3)

            a.metric("High Confidence", high)
            b.metric("Medium Confidence", medium)
            c.metric("Low Confidence", low)

            fig = px.histogram(
                df,
                x="Confidence",
                nbins=15,
                title="Confidence Score Distribution",
                color_discrete_sequence=["#7C3AED"]
            )

            fig.update_layout(
                xaxis_tickformat=".0%"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

            st.caption(
                "Confidence scores indicate model certainty, "
                "not measured detection accuracy."
            )

        # ==========================================
        # VIDEO ANALYTICS
        # ==========================================

        if "Frame" in df.columns:

            with st.container(border=True):

                frame_counts = (
                    df.groupby("Frame")
                    .size()
                    .reset_index(name="Detections")
                )

                fig = px.line(
                    frame_counts,
                    x="Frame",
                    y="Detections",
                    title="Detections Across Video Frames",
                    color_discrete_sequence=["#14B8A6"]
                )

                fig.update_traces(
                    fill="tozeroy",
                    line_width=2
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

                st.caption(
                    "Frames without detections are not "
                    "included in this chart."
                )

        # ==========================================
        # DETECTION TABLE
        # ==========================================

        with st.container(border=True):

            st.markdown("### Detection Details")

            display_df = df.copy()

            display_df["Confidence (%)"] = (
                display_df["Confidence"] * 100
            ).round(2)

            display_df = display_df.drop(
                columns=["Confidence"]
            )

            st.dataframe(
                display_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Confidence (%)": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%"
                    )
                }
            )

            st.download_button(
                "Download Detection Report (CSV)",
                data=df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="visiontrack_report.csv",
                mime="text/csv",
                use_container_width=True
            )

    else:

        st.warning(
            "No objects detected. Try lowering the "
            "confidence threshold or using a larger model."
        )

    # ==========================================
    # SESSION HISTORY
    # ==========================================

    with st.container(border=True):

        st.markdown("### Detection History")

        history = st.session_state.get(
            "history",
            []
        )

        if history:

            history_df = pd.DataFrame(history)

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Session History",
                data=history_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="visiontrack_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.caption("No session history available.")

        if st.button(
            "Clear Analytics History",
            use_container_width=True
        ):

            st.session_state["history"] = []

            st.session_state.pop(
                "latest_result",
                None
            )

            st.rerun()
