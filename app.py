                        use_container_width=True,
                        key="km_analyze_camera",
                    ):
                        render_results(camera_image)
                except Exception as error:
                    st.error(f"Could not process the captured photo: {error}")


def render_disease_guide():
    st.markdown('<div class="section-eyebrow">Reference information</div>', unsafe_allow_html=True)
    st.title("Rice Disease Guide")
    st.write(
        "Select a category to view a short general symptom description. "
        "These descriptions are informational and are not a diagnosis."
    )
    selected = st.selectbox("Choose a disease or category", list(DISPLAY_NAMES.values()))
    st.markdown(f"### {selected}")
    st.write(DISEASE_GUIDE[selected])

    st.divider()
    st.subheader("All supported categories")
    columns = st.columns(2)
    for index, name in enumerate(DISPLAY_NAMES.values()):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(DISEASE_GUIDE[name])


def render_about():
    st.markdown('<div class="section-eyebrow">Project information</div>', unsafe_allow_html=True)
    st.title("About KrishiMitra")
    st.write(
        "KrishiMitra presents the FedRice-XAI research workflow through a "
        "farmer-oriented interface. The deployed image classifier uses MobileNetV3-Small "
        "to screen rice leaf images across ten supported classes."
    )
    st.subheader("Research components")
    st.markdown(
        """
        - **Image classification:** MobileNetV3-Small.
        - **Federated learning experiments:** FedAvg and FedProx under IID and Non-IID settings.
        - **Personalization research:** client-specific model experiments.
        - **Explainability:** Grad-CAM visual explanations.
        - **Uncertainty analysis:** predictive entropy.
        """
    )
    st.warning(
        "This deployment currently runs the centralized ten-class checkpoint. "
        "The federated experiments are research results; a live federated "
        "client/server network is not included in this application."
    )


# --------------------------- Navigation and app shell ---------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">🌾</div>
          <div>
            <div class="brand-name">KrishiMitra</div>
            <div class="brand-sub">RICE LEAF HEALTH ASSISTANT</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("**Application status**")
    if MODEL_PATH.is_file():
        st.success("Model checkpoint found", icon="✅")
    else:
        st.error("Model checkpoint missing", icon="⚠️")
    st.caption(f"Compute device: {DEVICE}")
    st.divider()
    st.caption("Research prototype powered by FedRice-XAI.")

st.markdown(
    """
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
      <div>
        <div style="font-size:13px;color:#6a7b70;font-weight:700;letter-spacing:1px;">KRISHIMITRA</div>
        <div style="font-size:25px;font-weight:800;color:#173d28;">Rice Health Assistant</div>
      </div>
      <div style="font-size:12px;color:#627568;background:#edf5ef;border:1px solid #dce8df;padding:8px 13px;border-radius:20px;">
        AI-assisted screening
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PAGES = ["Home", "Detect Disease", "Disease Guide", "About"]
if "km_page" not in st.session_state:
    st.session_state["km_page"] = "Home"

selected_page = st.radio(
    "Main menu",
    PAGES,
    horizontal=True,
    key="km_page",
    label_visibility="collapsed",
    format_func=lambda page: {
        "Home": "🏠  Home",
        "Detect Disease": "📷  Detect Disease",
        "Disease Guide": "🌿  Disease Guide",
        "About": "ℹ️  About",
    }[page],
)

st.divider()

if selected_page == "Home":
    render_home()
elif selected_page == "Detect Disease":
    render_detection()
elif selected_page == "Disease Guide":
    render_disease_guide()
else:
    render_about()

st.divider()
st.markdown(
    '<div class="footer-note">KrishiMitra · FedRice-XAI research prototype · '
    'AI predictions should be verified by an agricultural expert.</div>',
    unsafe_allow_html=True,
)
