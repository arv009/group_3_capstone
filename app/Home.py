"""SecondLook entry point: the night mode and manager view toggles (top right), then the selected page.

Pages left out of a view are not just hidden from the menu: Streamlit won't open them by URL either.
"""
import streamlit as st

from lib import PAGES, ROLES, current_role

with st.container(key="topbar", horizontal=True, horizontal_alignment="right", gap="medium"):    # pinned top right (lib.py)
    st.toggle(":material/lightbulb: Night mode", key="night")
    st.toggle(":material/manage_accounts: Manager view", key="manager",
              help="Off: the loan officer view (Home, Applicant Review, AI Analyst). "
                   "On: the manager view, which adds the Portfolio Dashboard and the Model Card.")
pages = [st.Page(PAGES[k][0], title=PAGES[k][1], icon=PAGES[k][2], default=(k == "home")) for k in ROLES[current_role()]]
st.navigation(pages).run()
