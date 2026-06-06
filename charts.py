import plotly.graph_objects as go

def create_radar_chart(scores):
    categories = ["Skills", "Experience", "Projects", "Education"]
    values = [
        scores["skills_score"],
        scores["experience_score"],
        scores["projects_score"],
        scores["education_score"]
    ]

    values.append(values[0])
    categories.append(categories[0])

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Resume Match',
        line=dict(color='cyan')
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=False,
        title="Section-wise Match Analysis"
    )

    return fig