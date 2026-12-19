"""Scholar AI - Scientific Literature Intelligence & RAG Workspace.
Run with: streamlit run app.py
"""
from __future__ import annotations

import hashlib
from typing import Optional

import streamlit as st

import features as F
from demo_papers import DEMO_PAPERS
from papers import Paper, download_paper_text, pdf_bytes_to_text, search_arxiv
from rag import PaperIndex

st.set_page_config(
    page_title="Scholar AI | Intelligent RAG Research Workspace",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ========= SCHOLAR AI THEME ========= */
:root {
    --bg-body: #090d16;
    --bg-surface: #0e1626;
    --bg-card: rgba(17, 24, 39, 0.75);
    --bg-card-hover: rgba(24, 34, 56, 0.85);
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-card: rgba(99, 102, 241, 0.22);
    --border-card-hover: rgba(99, 102, 241, 0.45);
    --accent-indigo: #6366f1;
    --accent-violet: #8b5cf6;
    --accent-cyan: #38bdf8;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --glass-blur: blur(14px);
    --shadow-soft: 0 4px 20px rgba(0, 0, 0, 0.35);
    --shadow-hover: 0 8px 30px rgba(99, 102, 241, 0.22);
    --shadow-glow: 0 0 25px rgba(99, 102, 241, 0.25);
}

@keyframes pulseGlow {
    0%, 100% { opacity: 1; box-shadow: 0 0 6px rgba(16, 185, 129, 0.6); }
    50% { opacity: 0.5; box-shadow: 0 0 14px rgba(16, 185, 129, 0.9); }
}

@keyframes subtleFloat {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-3px); }
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--text-primary);
}

code, pre, .mono-font {
    font-family: 'JetBrains Mono', 'Source Code Pro', monospace !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton, [data-testid="stDeployButton"], .stAppDeployButton {
    display: none !important;
}

/* Streamlit Header - translucent so sidebar collapse/expand toggle is always accessible */
header[data-testid="stHeader"] {
    background: transparent !important;
}

.stApp {
    background-color: #060911 !important;
    background-image: 
        radial-gradient(ellipse 90% 55% at 50% -12%, rgba(99, 102, 241, 0.25) 0%, rgba(139, 92, 246, 0.14) 40%, transparent 75%),
        radial-gradient(circle 600px at 85% 18%, rgba(168, 85, 247, 0.08) 0%, transparent 60%),
        radial-gradient(circle 500px at 15% 40%, rgba(56, 189, 248, 0.07) 0%, transparent 60%) !important;
    background-attachment: fixed !important;
    color: var(--text-primary) !important;
}

.block-container {
    padding-top: 1rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
    width: 100% !important;
}

/* ================== Hero Section ================== */
.hero-container {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.9) 0%, rgba(14, 22, 38, 0.95) 100%);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    border: 1px solid var(--border-card);
    border-radius: 18px;
    padding: 30px 34px;
    margin-bottom: 24px;
    box-shadow: var(--shadow-soft);
    position: relative;
    overflow: hidden;
    border-left: 4px solid var(--accent-indigo);
}

.hero-container::before {
    content: '';
    position: absolute;
    top: -50px;
    right: -50px;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(99, 102, 241, 0.18) 0%, rgba(139, 92, 246, 0.08) 50%, transparent 70%);
    pointer-events: none;
    border-radius: 50%;
}

.hero-container::after {
    content: '';
    position: absolute;
    bottom: -40px;
    left: 25%;
    width: 260px;
    height: 260px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.08) 0%, transparent 65%);
    pointer-events: none;
    border-radius: 50%;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 14px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    background: rgba(99, 102, 241, 0.15);
    color: #a5b4fc;
    border: 1px solid rgba(99, 102, 241, 0.35);
    margin-bottom: 14px;
}

.pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-emerald);
    display: inline-block;
    animation: pulseGlow 2s ease-in-out infinite;
}

.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
    margin: 0 0 8px 0;
    color: #ffffff;
}

.gradient-title {
    background: linear-gradient(135deg, #818cf8 0%, #a78bfa 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-subtitle {
    font-size: 0.92rem;
    color: var(--text-muted);
    margin: 0 0 20px 0;
    max-width: 900px;
    line-height: 1.65;
}

/* ================== Stats & Badges ================== */
.stat-chips-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
}

.stat-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 15px;
    background: rgba(30, 41, 59, 0.55);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    font-size: 0.8rem;
    color: var(--text-secondary);
    transition: all 0.2s ease;
}

.stat-chip:hover {
    background: rgba(30, 41, 59, 0.85);
    border-color: rgba(99, 102, 241, 0.3);
    transform: translateY(-1px);
}

.stat-chip-label {
    color: var(--text-muted);
    font-weight: 500;
}

.stat-chip-val {
    font-weight: 700;
    color: #818cf8;
}

/* ================== Modern Cards (Glassmorphism) ================== */
.modern-card {
    background: var(--bg-card);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    border: 1px solid var(--border-card);
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: var(--shadow-soft);
}

.modern-card:hover {
    border-color: var(--border-card-hover);
    background: var(--bg-card-hover);
    box-shadow: var(--shadow-hover);
    transform: translateY(-2px);
}

.card-title {
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 6px;
    color: var(--text-primary);
    line-height: 1.4;
}

.card-title a {
    color: #ffffff !important;
    text-decoration: none;
}

.card-title a:hover {
    color: #818cf8 !important;
}

.card-meta-row {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}

.tag-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.73rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.15);
    color: #a5b4fc;
    border: 1px solid rgba(99, 102, 241, 0.3);
    transition: all 0.15s ease;
}

.tag-badge:hover { transform: scale(1.03); }

.tag-year {
    background: rgba(16, 185, 129, 0.15);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.tag-score {
    background: rgba(245, 158, 11, 0.15);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.3);
}

.tag-active {
    background: rgba(14, 165, 233, 0.15);
    color: #7dd3fc;
    border: 1px solid rgba(14, 165, 233, 0.3);
}

/* ================== Active Paper Context Bar ================== */
.active-paper-bar {
    background: rgba(17, 24, 39, 0.85);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-card);
    border-left: 4px solid var(--accent-indigo);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    box-shadow: var(--shadow-soft);
    transition: all 0.2s ease;
}

.active-paper-bar:hover {
    box-shadow: var(--shadow-hover);
    border-color: var(--border-card-hover);
}

.active-paper-text {
    font-size: 0.95rem;
    color: #ffffff;
    font-weight: 600;
}

/* ================== Tabs Styling ================== */
/* ================== Interactive & Tactile Tab Group ================== */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(12, 17, 30, 0.75) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    gap: 6px !important;
    box-shadow: 0 4px 22px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    margin-bottom: 24px !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 9px 20px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border: 1px solid transparent !important;
    color: #94a3b8 !important;
    background: transparent !important;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #f8fafc !important;
    background: rgba(255, 255, 255, 0.06) !important;
}

.stTabs [aria-selected="true"] {
    background: rgba(99, 102, 241, 0.22) !important;
    border: 1px solid rgba(129, 140, 248, 0.45) !important;
    border-bottom: 2px solid #818cf8 !important;
    color: #ffffff !important;
    box-shadow: 0 4px 18px rgba(99, 102, 241, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.15) !important;
    transform: translateY(-1px) !important;
}

/* ================== Buttons ================== */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 9px 18px;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    border: 1px solid rgba(255, 255, 255, 0.12);
    background: rgba(30, 41, 59, 0.6);
    color: #e2e8f0;
}

.stButton > button:hover {
    background: rgba(99, 102, 241, 0.25);
    border-color: var(--accent-indigo);
    color: #ffffff;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25);
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0px);
}

/* ================== SIDEBAR - Clean & Responsive ================== */
section[data-testid="stSidebar"] {
    background: #0c101d !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

/* Ensure the sidebar toggle icon is high contrast and easy to click */
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button {
    color: #ffffff !important;
    background: rgba(255, 255, 255, 0.1) !important;
    border-radius: 8px !important;
}

.sidebar-brand-box {
    padding: 20px;
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 14px;
    margin-bottom: 18px;
    text-align: center;
}

.sidebar-title {
    font-size: 1.3rem;
    font-weight: 800;
    margin: 6px 0 2px 0;
    color: #ffffff !important;
}

.active-paper-sidebar {
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-left: 3px solid var(--accent-indigo);
    border-radius: 10px;
    padding: 14px 16px;
    margin-top: 10px;
    margin-bottom: 14px;
}

/* ================== Chat Tweaks ================== */
[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    border: 1px solid var(--border-card);
    background: rgba(17, 24, 39, 0.7);
    backdrop-filter: blur(8px);
    box-shadow: var(--shadow-soft);
}

.citation-card {
    background: rgba(15, 23, 42, 0.85);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-left: 3px solid var(--accent-indigo);
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 10px;
    font-size: 0.85rem;
    color: #cbd5e1;
}

/* ================== Empty & Callout States ================== */
.empty-box {
    text-align: center;
    padding: 36px 28px;
    background: rgba(17, 24, 39, 0.55);
    backdrop-filter: blur(8px);
    border: 2px dashed rgba(99, 102, 241, 0.3);
    border-radius: 16px;
    margin: 18px 0;
    transition: all 0.2s ease;
}

.empty-box:hover {
    border-color: rgba(99, 102, 241, 0.5);
    background: rgba(17, 24, 39, 0.75);
}

.analogy-callout {
    background: rgba(99, 102, 241, 0.12);
    backdrop-filter: blur(6px);
    border-left: 3px solid var(--accent-violet);
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 6px;
    font-size: 0.86rem;
    color: #c7d2fe;
}

.section-badge {
    font-size: 0.74rem;
    text-transform: uppercase;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #818cf8;
    margin-bottom: 6px;
    display: inline-block;
}

/* ================== Input Fields ================== */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    transition: all 0.2s ease;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent-indigo) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
    background: rgba(15, 23, 42, 0.95) !important;
}

/* ================== Expander & Containers ================== */
.streamlit-expanderHeader {
    background: rgba(30, 41, 59, 0.4) !important;
    border-radius: 10px !important;
    font-weight: 600;
    color: #e2e8f0 !important;
}

[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
    background: rgba(17, 24, 39, 0.5);
    backdrop-filter: blur(6px);
}

/* ================== Production SaaS Top Navbar (21st.dev Style) ================== */
.top-nav-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: rgba(10, 14, 26, 0.85);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.45);
}
.nav-left {
    display: flex;
    align-items: center;
    gap: 12px;
}
.nav-sidebar-toggle {
    color: #a5b4fc;
    font-weight: 700;
    font-size: 0.9rem;
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 6px;
    padding: 3px 8px;
    letter-spacing: -1px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
}
.nav-brand {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
    display: inline-flex;
    align-items: center;
}
.glow-ai {
    color: #c084fc;
    text-shadow: 0 0 14px rgba(192, 132, 252, 0.75);
    font-weight: 800;
}
.top-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 12px;
    border-radius: 20px;
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #94a3b8;
    letter-spacing: 0.02em;
}
.nav-right {
    display: flex;
    align-items: center;
    gap: 10px;
}
.nav-stop-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.78rem;
    color: #64748b;
    padding: 5px 10px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
}
.stop-icon {
    color: #f43f5e;
    font-size: 0.65rem;
    opacity: 0.75;
}
.nav-icon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #94a3b8;
    cursor: pointer;
    transition: all 0.2s ease;
}
.nav-icon-btn:hover {
    color: #ffffff;
    background: rgba(255, 255, 255, 0.08);
}
.nav-deploy-btn {
    display: inline-flex;
    align-items: center;
    padding: 5px 16px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    color: #f1f5f9;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(168, 85, 247, 0.28));
    border: 1px solid rgba(168, 85, 247, 0.55);
    box-shadow: 0 0 16px rgba(168, 85, 247, 0.28);
    cursor: default;
    transition: all 0.2s ease;
}

/* Feature Showcase & Headings */
.synth-page-title {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    color: #ffffff !important;
    margin: 6px 0 4px 0 !important;
}
.synth-page-sub {
    font-size: 0.90rem !important;
    color: #94a3b8 !important;
    margin: 0 0 16px 0 !important;
    font-weight: 400 !important;
}

/* Suggested Research Frontier Pills */
div[data-testid="column"]:has(button[key^="synth_preset"]) button,
div[data-testid="stButton"] > button[key^="synth_preset"] {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 9999px !important;
    color: #cbd5e1 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 5px 14px !important;
    white-space: nowrap !important;
    height: auto !important;
    box-shadow: none !important;
    transition: all 0.15s ease !important;
}
div[data-testid="column"]:has(button[key^="synth_preset"]) button:hover,
div[data-testid="stButton"] > button[key^="synth_preset"]:hover {
    background: rgba(30, 41, 59, 0.85) !important;
    border-color: rgba(129, 140, 248, 0.45) !important;
    color: #ffffff !important;
    transform: translateY(-1px) !important;
}

/* Integrated Command & Action Bar Container */
div[data-testid="stVerticalBlockBorderWrapper"]:has(#cmd-bar-anchor) {
    background: rgba(11, 16, 29, 0.8) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    padding: 14px 20px 14px 20px !important;
    margin-top: 14px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35) !important;
}
.cmd-bar-title {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #64748b;
    text-transform: uppercase;
    margin-bottom: 8px;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
}
.slider-label-center {
    text-align: center;
    font-size: 0.82rem;
    color: #cbd5e1;
    font-weight: 500;
    margin-bottom: 2px;
}

/* Primary Discover Papers Royal Blue Gradient Button */
div[data-testid="stButton"] > button[key="synth_search_btn"],
div[data-testid="stButton"] > button:has(div:contains("Discover Papers")),
div[data-testid="stButton"] > button:has(span:contains("Discover Papers")) {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 50%, #4338ca 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(147, 197, 253, 0.4) !important;
    box-shadow: 0 4px 18px rgba(37, 99, 235, 0.45) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    font-size: 0.92rem !important;
    padding: 10px 22px !important;
    height: 44px !important;
    margin-top: 10px !important;
}
div[data-testid="stButton"] > button[key="synth_search_btn"]:hover,
div[data-testid="stButton"] > button:has(div:contains("Discover Papers")):hover,
div[data-testid="stButton"] > button:has(span:contains("Discover Papers")):hover {
    box-shadow: 0 6px 24px rgba(37, 99, 235, 0.75) !important;
    border-color: rgba(191, 219, 254, 0.8) !important;
    transform: translateY(-1px) !important;
}

/* Blueprint Gridlines Workspace Panel */
.workspace-panel {
    background-color: #060a14;
    background-image: 
        linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
    background-size: 26px 26px;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 18px 24px 18px 24px;
    margin-top: 8px;
    margin-bottom: 22px;
    position: relative;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.4);
}
.workspace-header {
    font-size: 0.82rem;
    color: #64748b;
    font-weight: 500;
    margin-bottom: 64px;
}
.workspace-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.workspace-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.88rem;
}
.status-check {
    color: #10b981;
    font-weight: 700;
}
.status-title {
    color: #10b981;
    font-weight: 600;
}
.status-sub {
    color: #94a3b8;
}
.workspace-sparkle {
    font-size: 1.6rem;
    color: rgba(255, 255, 255, 0.28);
    line-height: 1;
    filter: drop-shadow(0 0 6px rgba(255, 255, 255, 0.2));
}

/* Slider Track & Thumb Styling */
[data-testid="stSlider"] div[role="slider"] {
    background: #818cf8 !important;
    border: 2px solid #ffffff !important;
    box-shadow: 0 0 14px rgba(129, 140, 248, 0.9) !important;
    width: 18px !important;
    height: 18px !important;
}
[data-testid="stSlider"] div[data-baseweb="slider"] {
    margin-top: -6px !important;
}

/* Text Input Height & Padding in Command Bar */
.stTextInput > div > div > input {
    background: rgba(11, 16, 29, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    height: 44px !important;
    font-size: 0.95rem !important;
    padding-left: 16px !important;
    padding-right: 14px !important;
    margin-top: 0px !important;
    transition: all 0.2s ease !important;
    caret-color: #818cf8 !important;
}

.stTextInput > div > div > input::placeholder {
    color: #64748b !important;
    font-style: normal !important;
    font-weight: 400 !important;
    font-size: 0.88rem !important;
}

.stTextInput > div > div > input:focus {
    border-color: rgba(99, 102, 241, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2) !important;
    background: rgba(11, 16, 29, 0.95) !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- session state
def init_state() -> None:
    st.session_state.setdefault("papers", {})  # id -> Paper
    st.session_state.setdefault("index", PaperIndex())
    st.session_state.setdefault("chats", {})  # scope key -> list of messages
    st.session_state.setdefault("search_results", [])
    st.session_state.setdefault("outputs", {})  # cached feature outputs
    st.session_state.setdefault("active_id", None)
    st.session_state.setdefault("search_query_preset", "")
    st.session_state.setdefault("synth_topic_input", "")
    st.session_state.setdefault("synth_n_papers", 5)
    if "synth_papers" not in st.session_state:
        st.session_state["synth_papers"] = []


init_state()


def add_to_library(paper: Paper, show_toast: bool = True) -> int:
    """Index a paper into FAISS and set as active paper."""
    if paper.id in st.session_state.papers:
        st.session_state.active_id = paper.id
        if show_toast:
            st.toast(f"'{paper.title[:30]}...' is already in your library.", icon="ℹ️")
        return len(st.session_state.papers[paper.id].text.split())

    try:
        with st.spinner(f"Reading & embedding '{paper.title[:35]}...' into FAISS..."):
            if not paper.text:
                paper.text = download_paper_text(paper)
            if len(paper.text.strip()) < 50:
                paper.text = paper.abstract or paper.text
            n = st.session_state.index.add_paper(paper.id, paper.title, paper.text)
            st.session_state.papers[paper.id] = paper
            st.session_state.active_id = paper.id
        if show_toast:
            st.toast(f"Indexed '{paper.title[:32]}...' ({n} dense chunks)", icon="🚀")
        return n
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not index paper: {e}")
        return 0


def process_uploaded_pdf(uploaded_file, origin_name: str = "") -> Optional[Paper]:
    """Helper to process any uploaded PDF anywhere in the app."""
    if uploaded_file is None:
        return None

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.md5(file_bytes).hexdigest()[:10]
    pid = f"pdf-{file_hash}"

    if pid in st.session_state.papers:
        st.session_state.active_id = pid
        return st.session_state.papers[pid]

    try:
        with st.spinner(f"Extracting layout and text from '{uploaded_file.name}'..."):
            extracted = pdf_bytes_to_text(file_bytes)
            if not extracted or len(extracted.strip()) < 40:
                st.error(
                    f"⚠️ Could not extract text layer from '{uploaded_file.name}'. "
                    "If this PDF is an image scan, please copy and paste the raw text into Tab 1."
                )
                return None

            clean_title = uploaded_file.name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
            paper = Paper(
                id=pid,
                title=clean_title,
                text=extracted,
                year=2024,
                authors=["Uploaded Document"],
            )
            add_to_library(paper)
            st.session_state.active_id = pid
            return paper
    except Exception as e:  # noqa: BLE001
        st.error(f"Error reading PDF: {e}")
        return None


def render_active_paper_banner(tab_name: str) -> Optional[Paper]:
    """Renders a sleek top bar showing current active target, quick switcher, and fast PDF drop."""
    papers = st.session_state.papers
    if not papers:
        st.markdown(
            f"""
            <div class="empty-box">
                <span style="font-size: 2.2rem;">📂</span>
                <h4 style="margin: 8px 0 4px 0; color: #f8fafc;">No Research Paper Loaded for {tab_name}</h4>
                <p style="color: #94a3b8; font-size: 0.88rem; margin: 0 0 14px 0;">
                    Add a paper in <b>Tab 1 (Ingest)</b>, click a demo paper in the sidebar, or drop a PDF below:
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        up = st.file_uploader(f"Quick upload PDF for {tab_name}:", type=["pdf"], key=f"quick_drop_{tab_name}")
        if up is not None:
            p = process_uploaded_pdf(up, tab_name)
            if p:
                st.rerun()
            return p
        return None

    ids = list(papers.keys())
    active_id = st.session_state.active_id
    if active_id not in ids:
        active_id = ids[0]
        st.session_state.active_id = active_id

    col_target, col_switch = st.columns([3, 2])
    with col_target:
        current_paper = papers[active_id]
        st.markdown(
            f"""
            <div class="active-paper-bar">
                <div>
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: #818cf8; font-weight: 700; letter-spacing: 0.05em;">Current Target ({tab_name})</div>
                    <div class="active-paper-text">{current_paper.title[:75]}...</div>
                    <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 2px;">
                        <span>📅 {current_paper.year or 'N/A'}</span> &bull;
                        <span>✍️ {', '.join(current_paper.authors[:2]) if current_paper.authors else 'Author N/A'}</span>
                    </div>
                </div>
                <div>
                    <span class="tag-badge tag-active">● Active Target</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_switch:
        selected_id = st.selectbox(
            "Switch Target Paper:",
            ids,
            index=ids.index(active_id),
            format_func=lambda i: f"📄 {papers[i].title[:48]}...",
            key=f"bar_switch_{tab_name}",
        )
        if selected_id != active_id:
            st.session_state.active_id = selected_id
            st.rerun()

    return papers[st.session_state.active_id]


def generate_and_show(key: str, button_label: str, fn, icon: str = "⚡") -> None:
    """Run a feature on button click and display formatted markdown."""
    col_btn, _ = st.columns([2, 3])
    with col_btn:
        clicked = st.button(f"{icon} {button_label}", key=f"btn_{key}", use_container_width=True)

    if clicked:
        with st.spinner("🧠 Gemini is analyzing the literature..."):
            try:
                st.session_state.outputs[key] = fn()
            except Exception as e:  # noqa: BLE001
                st.error(f"Generation error: {e}")

    if key in st.session_state.outputs:
        with st.container(border=True):
            st.markdown(st.session_state.outputs[key])


# ---------------------------------------------------------------- sidebar
papers = st.session_state.papers
index = st.session_state.index
total_chunks = len(index.chunks)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-box">
            <span style="font-size: 2rem;">🔬</span>
            <div class="sidebar-title">Scholar AI</div>
            <span style="font-size: 0.72rem; color: rgba(255,255,255,0.6); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;">
                Grounded RAG Workspace
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fast 1-Click Demo Paper Loaders
    st.markdown("<div class='section-badge'>🚀 Instant Demo Papers</div>", unsafe_allow_html=True)
    st.caption("Click to load pre-indexed seminal research for testing:")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("Transformer", help="Load 'Attention Is All You Need'", use_container_width=True):
            add_to_library(DEMO_PAPERS["demo-attention"])
            st.rerun()
    with col_d2:
        if st.button("RAG Paper", help="Load 'Retrieval-Augmented Generation' (Lewis et al.)", use_container_width=True):
            add_to_library(DEMO_PAPERS["demo-rag"])
            st.rerun()

    st.markdown("---")

    # Quick PDF Upload
    st.markdown("<div class='section-badge'>📁 Fast PDF Upload</div>", unsafe_allow_html=True)
    st.caption("Drop any PDF to immediately index:")
    side_up = st.file_uploader("Upload PDF", type=["pdf"], key="side_pdf_drop", label_visibility="collapsed")
    if side_up is not None:
        new_p = process_uploaded_pdf(side_up, "Sidebar")
        if new_p:
            st.rerun()

    st.markdown("---")

    # Paper Library & Active Paper Selector
    st.markdown("<div class='section-badge'>📚 Paper Library</div>", unsafe_allow_html=True)
    if papers:
        ids = list(papers.keys())
        active_id = st.session_state.active_id
        if active_id not in ids:
            active_id = ids[0]
            st.session_state.active_id = active_id

        selected_id = st.selectbox(
            "Active Target Paper:",
            ids,
            index=ids.index(active_id),
            format_func=lambda i: f"📄 {papers[i].title[:45]}...",
            key="sidebar_select_paper",
        )
        st.session_state.active_id = selected_id
        active_target = papers.get(selected_id)

        if active_target:
            st.markdown(
                f"""
                <div class="active-paper-sidebar">
                    <div style="font-size: 0.72rem; text-transform: uppercase; color: rgba(255,255,255,0.6); font-weight: 700; margin-bottom: 4px;">Target Details</div>
                    <div style="font-weight: 700; font-size: 0.86rem; color: #ffffff; line-height: 1.35; margin-bottom: 6px;">
                        {active_target.title}
                    </div>
                    <div style="font-size: 0.76rem; color: rgba(255,255,255,0.65);">
                        📅 <b>Year:</b> {active_target.year or 'N/A'}<br>
                        ✍️ <b>Authors:</b> {', '.join(active_target.authors[:2]) if active_target.authors else 'Unknown'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No papers loaded yet. Try a 1-click demo button above!")

    # Live stats
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; font-size: 0.82rem; color: rgba(255,255,255,0.6); margin-top: 10px; margin-bottom: 6px;">
            <span>📚 Library Papers:</span>
            <b style="color: #ffffff;">{len(papers)}</b>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.82rem; color: rgba(255,255,255,0.6); margin-bottom: 14px;">
            <span>🧩 FAISS Vector Chunks:</span>
            <b style="color: rgba(167,139,250,1);">{total_chunks}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if papers:
        if st.button("🗑️ Clear Paper Library", use_container_width=True):
            st.session_state.papers = {}
            st.session_state.index = PaperIndex()
            st.session_state.chats = {}
            st.session_state.outputs = {}
            st.session_state.active_id = None
            st.toast("Paper library cleared.", icon="🗑️")
            st.rerun()


# ---------------------------------------------------------------- hero header & top nav
st.markdown(
    """
    <div class="top-nav-bar">
        <div class="nav-left">
            <div class="nav-brand">
                Scholar<span class="glow-ai">AI</span>
            </div>
            <span class="top-pill">
                <span class="pulse-dot"></span> v1.2.0 &bull; faiss-dense
            </span>
        </div>
        <div class="nav-right">
            <span class="nav-stop-btn">
                <span class="stop-icon">■</span> Sto
            </span>
            <span class="nav-icon-btn" title="Share">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8"/><polyline points="16 6 12 2 8 6"/><line x1="12" y1="2" x2="12" y2="15"/></svg>
            </span>
            <span class="nav-icon-btn" title="Duplicate">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
            </span>
            <span class="nav-icon-btn" title="Download">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            </span>
            <div class="nav-deploy-btn">
                Der
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- tabs layout
(
    tab_synth,
    tab_add,
    tab_sum,
    tab_chat,
    tab_cmp,
) = st.tabs(
    [
        "📖 Literature Synthesis",
        "📕 Ingest Papers",
        "📝 Summarizer",
        "💬 RAG Chat",
        "📊 Compare Papers",
    ]
)

# ---------------------------------------------------------------- tab 1: ingest papers
with tab_add:
    st.subheader("📥 Ingest Academic Literature into Vector Store")
    st.caption("Harvest real papers from the arXiv API, upload local PDFs with layout extraction, or paste manuscript text.")

    mode = st.radio(
        "Select Ingestion Method",
        ["🔍 ArXiv API Live Search", "📄 Upload Local PDF Document", "✏️ Paste Raw Paper Text"],
        horizontal=True,
    )

    if mode == "🔍 ArXiv API Live Search":
        st.markdown("<div class='section-badge'>Suggested Research Frontiers:</div>", unsafe_allow_html=True)
        col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
        with col_s1:
            if st.button("Transformer Attention", use_container_width=True):
                st.session_state.search_query_preset = "Attention Is All You Need Transformer"
        with col_s2:
            if st.button("RAG Hallucinations", use_container_width=True):
                st.session_state.search_query_preset = "Retrieval Augmented Generation Hallucination"
        with col_s3:
            if st.button("LLM Reasoning & CoT", use_container_width=True):
                st.session_state.search_query_preset = "Chain of Thought Reasoning Large Language Models"
        with col_s4:
            if st.button("Diffusion Models", use_container_width=True):
                st.session_state.search_query_preset = "Diffusion Probabilistic Models Generative"
        with col_s5:
            if st.button("Agentic AI Workflows", use_container_width=True):
                st.session_state.search_query_preset = "Autonomous LLM Multi-Agent Workflows"

        col_q, col_n, col_btn = st.columns([5, 2, 2])
        with col_q:
            query = st.text_input(
                "Search query / topic / author",
                value=st.session_state.search_query_preset,
                placeholder="e.g. self-attention mechanisms in neural translation",
                label_visibility="collapsed",
            )
        with col_n:
            n_results = st.slider("Results Count", 3, 15, 6, label_visibility="collapsed")
        with col_btn:
            search_clicked = st.button("🔎 Search ArXiv", use_container_width=True)

        if search_clicked and query.strip():
            with st.spinner("Connecting to ArXiv API & fetching metadata..."):
                try:
                    st.session_state.search_results = search_arxiv(query.strip(), n_results)
                except Exception as e:  # noqa: BLE001
                    st.error(f"ArXiv query failed: {e}")

        if st.session_state.search_results:
            st.markdown(f"**Discovered {len(st.session_state.search_results)} Papers on ArXiv:**")
            for p in st.session_state.search_results:
                is_added = p.id in st.session_state.papers
                authors_str = ", ".join(p.authors) if p.authors else "Unknown Authors"

                st.markdown(
                    f"""
                    <div class="modern-card">
                        <div class="card-title"><a href="{p.url}" target="_blank" style="text-decoration: none; color: #ffffff;">{p.title}</a></div>
                        <div class="card-meta-row">
                            <span class="tag-badge tag-year">📅 {p.year}</span>
                            <span class="tag-badge">🆔 {p.id}</span>
                            <span>✍️ {authors_str}</span>
                        </div>
                        <p style="font-size: 0.88rem; color: #cbd5e1; line-height: 1.55; margin-bottom: 12px;">
                            {p.abstract[:360]}...
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                col_link, col_act = st.columns([3, 2])
                with col_link:
                    st.markdown(f"[🔗 View on ArXiv]({p.url}) &bull; [📥 Direct PDF]({p.pdf_url})")
                with col_act:
                    if is_added:
                        st.button("✅ Already in Library", key=f"btn_in_{p.id}", disabled=True, use_container_width=True)
                    else:
                        if st.button("➕ Index into Vector DB", key=f"btn_add_{p.id}", use_container_width=True):
                            add_to_library(p)
                            st.rerun()

    elif mode == "📄 Upload Local PDF Document":
        st.markdown(
            """
            <div class="modern-card">
                <div class="card-title">📄 Local PDF Document Ingestion Pipeline</div>
                <p style="color: #94a3b8; font-size: 0.88rem; margin: 0 0 14px 0;">
                    Upload any research paper in PDF format. Text layers will be parsed using <code>pypdf</code> with layout preservation, 
                    chunked into 220-word overlapping windows, embedded using <code>all-MiniLM-L6-v2</code>, and indexed in FAISS.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        up_main = st.file_uploader("Select PDF Document to Index", type=["pdf"], key="main_pdf_uploader")
        if up_main is not None:
            paper_obj = process_uploaded_pdf(up_main, "Main Ingest Tab")
            if paper_obj:
                st.success(f"🎉 Successfully ingested '{paper_obj.title}'! It is now the active target across all analysis tabs.")

    else:
        st.markdown(
            """
            <div class="modern-card">
                <div class="card-title">✏️ Raw Manuscript Text Ingestion</div>
                <p style="color: #8b839e; font-size: 0.88rem; margin: 0 0 10px 0;">
                    Ideal for unpublished manuscripts, draft sections, or scanned papers converted to plain text.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        title = st.text_input("Document / Manuscript Title", value="My Academic Draft")
        text = st.text_area("Paste Paper Text / Sections", height=240, placeholder="Paste paper sections, abstract, methodology, results...")
        if st.button("🚀 Index Pasted Text into Vector DB", use_container_width=True) and text.strip():
            pid = "paste-" + hashlib.md5(text.encode()).hexdigest()[:8]
            add_to_library(Paper(id=pid, title=title.strip() or "Custom Academic Draft", text=text))
            st.rerun()

# ---------------------------------------------------------------- tab: literature synthesis
with tab_synth:
    st.markdown(
        """
        <div class="synth-page-title">Cross-Paper Literature Synthesis Engine</div>
        <div class="synth-page-sub">Cross-Paper literature synthesis SaaS workflow</div>
        """,
        unsafe_allow_html=True,
    )

    col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
    with col_s1:
        if st.button("🟢 Transformer Architectures", key="synth_preset_1", use_container_width=True):
            st.session_state["synth_topic_input"] = "Transformer self-attention mechanisms neural networks"
    with col_s2:
        if st.button("🔵 RAG & Hallucinations", key="synth_preset_2", use_container_width=True):
            st.session_state["synth_topic_input"] = "Retrieval Augmented Generation hallucination mitigation"
    with col_s3:
        if st.button("🟣 LLM Chain-of-Thought", key="synth_preset_3", use_container_width=True):
            st.session_state["synth_topic_input"] = "Chain of Thought reasoning large language models"
    with col_s4:
        if st.button("🟣 Diffusion Models", key="synth_preset_4", use_container_width=True):
            st.session_state["synth_topic_input"] = "Denoising diffusion probabilistic models image generation"
    with col_s5:
        if st.button("🟣 Multi-Agent LLM", key="synth_preset_5", use_container_width=True):
            st.session_state["synth_topic_input"] = "Multi-agent LLM collaboration autonomous workflows"

    with st.container(border=True):
        st.markdown(
            """
            <div id="cmd-bar-anchor"></div>
            <div class="cmd-bar-title">INTEGRATED COMMAND & ACTION BAR</div>
            """,
            unsafe_allow_html=True,
        )
        col_topic, col_count, col_go = st.columns([5, 3, 2.5])
        with col_topic:
            current_topic = st.session_state.get("synth_topic_input", "")
            synth_topic = st.text_input(
                "Topic",
                value=current_topic,
                placeholder="e.g. Transformer architectures, RAG hallucinations...",
                key="synth_topic_field",
                label_visibility="collapsed",
            )
        with col_count:
            cur_limit = st.session_state.get("synth_n_papers", 5)
            st.markdown(f"<div class='slider-label-center'>Paper Limit: {cur_limit}</div>", unsafe_allow_html=True)
            n_papers = st.slider("Paper Limit", 3, 10, 5, key="synth_n_papers", label_visibility="collapsed")
        with col_go:
            search_synth = st.button("🔍 Discover Papers", key="synth_search_btn", use_container_width=True)

    if search_synth and synth_topic.strip():
        with st.spinner("Querying ArXiv API for relevant publications..."):
            try:
                found = search_arxiv(synth_topic.strip(), n_papers)
                if not found:
                    st.warning("No papers found for this topic. Try broadening your search terms.")
                st.session_state["synth_papers"] = found
                st.session_state.outputs.pop("synthesis", None)
            except Exception as e:  # noqa: BLE001
                st.error(f"ArXiv search failed: {e}")

    synth_papers = st.session_state.get("synth_papers", [])

    st.markdown(
        f"""
        <div class="workspace-panel">
            <div class="workspace-header">
                AI Papers Indicator &mdash; Ready for cross-paper synthesis
            </div>
            <div class="workspace-footer">
                <div class="workspace-status">
                    <span class="status-check">✓</span>
                    <span class="status-title">{len(synth_papers)} Papers Discovered</span>
                    <span class="status-sub">&mdash; Ready for cross-paper synthesis</span>
                </div>
                <div class="workspace-sparkle">✦</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if synth_papers:
        for p in synth_papers:
            authors_str = ", ".join(p.authors[:3]) if p.authors else "Unknown"
            if len(p.authors) > 3:
                authors_str += " et al."
            st.markdown(
                f"""
                <div class="modern-card">
                    <div class="card-title">{p.title}</div>
                    <div class="card-meta-row">
                        <span class="tag-badge tag-year">📅 {p.year}</span>
                        <span class="tag-badge">🆔 {p.id}</span>
                        <span>✍️ {authors_str}</span>
                    </div>
                    <p style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.55; margin: 0;">
                        {p.abstract[:280]}...
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_synth_btn, col_synth_lib, _ = st.columns([2, 2, 3])
        with col_synth_btn:
            run_synthesis = st.button(
                "⚡ Generate Literature Synthesis",
                key="synth_generate_btn",
                use_container_width=True,
            )
        with col_synth_lib:
            add_all = st.button(
                "📚 Add All to Library",
                key="synth_add_all_btn",
                use_container_width=True,
            )

        if add_all:
            for p in synth_papers:
                add_to_library(p, show_toast=False)
            st.toast(f"Added {len(synth_papers)} papers to your library.", icon="📚")
            st.rerun()

        if run_synthesis:
            with st.spinner("Synthesizing findings across all papers..."):
                try:
                    st.session_state.outputs["synthesis"] = F.literature_synthesis(
                        synth_topic, synth_papers
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(f"Synthesis generation failed: {e}")

    # Always show synthesis output when available
    if "synthesis" in st.session_state.outputs:
        synth_text = st.session_state.outputs["synthesis"]
        stats = F.calculate_detector_risk(synth_text)

        st.markdown("---")
        col_hdr, col_hum_btn = st.columns([4, 2])
        with col_hdr:
            st.markdown(
                """
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
                    <span style="font-size: 1.4rem;">📖</span>
                    <span style="font-size: 1.15rem; font-weight: 700; color: #ffffff;">Academic Literature Synthesis</span>
                    <span class="tag-badge" style="background: rgba(16, 185, 129, 0.15); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.3);">
                        🛡️ Human-Stylistics Grounded
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_hum_btn:
            do_humanize = st.button(
                "🪄 Humanize",
                key="btn_run_humanizer",
                use_container_width=True,
                help="Applies high-burstiness rewriting with authentic human scholarly cadence",
            )

        score_color = "#10b981" if stats["human_score"] >= 80 else "#f59e0b"
        trigger_badge = (
            "<span style='color: #10b981;'>✓ 0 AI Triggers</span>"
            if not stats["found_triggers"]
            else f"<span style='color: #f43f5e;'>⚠️ Triggers: {', '.join(stats['found_triggers'][:3])}</span>"
        )
        st.markdown(
            f"""
            <div style="display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 12px; font-size: 0.82rem; color: #94a3b8; background: rgba(15, 23, 42, 0.6); padding: 8px 14px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.06);">
                <span>Estimated Human Score: <b style="color: {score_color};">{stats['human_score']}%</b></span>
                <span>•</span>
                <span>Burstiness (Variance): <b style="color: #cbd5e1;">σ={stats['burstiness_std']}</b></span>
                <span>•</span>
                <span>Avg Sentence Length: <b style="color: #cbd5e1;">{stats['mean_length']} words</b></span>
                <span>•</span>
                <span>{trigger_badge}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if do_humanize:
            with st.spinner("🪄 Humanizing prose with high sentence burstiness & authentic scholarly cadence..."):
                try:
                    st.session_state.outputs["humanized"] = F.humanize_academic_text(synth_text)
                    st.toast("Prose successfully humanized!", icon="✨")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Humanization failed: {e}")

        humanized_text = st.session_state.outputs.get("humanized")
        if humanized_text:
            tab_view_hum, tab_view_orig = st.tabs(["🪄 Humanized Version", "📄 Original Synthesis"])
            with tab_view_hum:
                h_stats = F.calculate_detector_risk(humanized_text)
                st.markdown(
                    f"""
                    <div style="margin-bottom: 8px; font-size: 0.80rem; color: #10b981;">
                        ✓ High Sentence Burstiness (σ={h_stats['burstiness_std']}) &bull; Zero generic AI clichés &bull; Natural scholarly voice
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.container(border=True):
                    st.markdown(humanized_text)
                col_dl_h, _ = st.columns([2, 5])
                with col_dl_h:
                    synth_filename = "humanized_synthesis_" + (synth_topic[:25].replace(" ", "_") if synth_topic else "review") + ".md"
                    st.download_button(
                        "📥 Download Humanized Report (.md)",
                        humanized_text,
                        synth_filename,
                        "text/markdown",
                        key="dl_humanized_btn",
                        use_container_width=True,
                    )
            with tab_view_orig:
                with st.container(border=True):
                    st.markdown(synth_text)
                col_dl_o, _ = st.columns([2, 5])
                with col_dl_o:
                    st.download_button(
                        "📥 Download Original Synthesis (.md)",
                        synth_text,
                        "synthesis_original.md",
                        "text/markdown",
                        key="dl_orig_btn",
                        use_container_width=True,
                    )
        else:
            with st.container(border=True):
                st.markdown(synth_text)
            col_dl, _ = st.columns([2, 5])
            with col_dl:
                synth_filename = "synthesis_" + (synth_topic[:30].replace(" ", "_") if synth_topic else "synthesis") + ".md"
                st.download_button(
                    "📥 Download Synthesis as Markdown",
                    synth_text,
                    synth_filename,
                    "text/markdown",
                    key="dl_standard_btn",
                    use_container_width=True,
                )

    # Standalone Humanizer Tool for Any Academic Text
    with st.expander("🪄 Quick Academic Humanizer (Paste Any Draft)", expanded=False):
        st.caption("Paste any academic draft or summary here to humanize the prose by infusing high sentence burstiness and scholarly perplexity:")
        user_raw_text = st.text_area(
            "Text to Humanize:",
            placeholder="Paste any academic draft or summary here to humanize...",
            height=140,
            key="custom_raw_text_to_humanize",
        )
        if st.button("⚡ Humanize This Text", key="btn_humanize_custom", use_container_width=False):
            if user_raw_text.strip():
                with st.spinner("Rewriting prose with high sentence variance and human academic cadence..."):
                    try:
                        st.session_state.outputs["custom_humanized"] = F.humanize_academic_text(user_raw_text.strip())
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Humanization failed: {e}")
            else:
                st.warning("Please paste some text first.")

        if "custom_humanized" in st.session_state.outputs:
            st.markdown("#### ✨ Humanized Result:")
            c_text = st.session_state.outputs["custom_humanized"]
            c_stats = F.calculate_detector_risk(c_text)
            st.markdown(
                f"<span style='font-size: 0.8rem; color: #10b981;'>Estimated Human Score: <b>{c_stats['human_score']}%</b> | Burstiness σ={c_stats['burstiness_std']} | {len(c_stats['found_triggers'])} AI Triggers</span>",
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.markdown(c_text)
            st.download_button(
                "📥 Download Humanized Text",
                c_text,
                "humanized_academic_text.md",
                "text/markdown",
                key="dl_custom_hum",
            )

# ---------------------------------------------------------------- tab 2: summarize
with tab_sum:
    st.subheader("📝 Multi-Resolution Paper Synthesis")
    target_paper = render_active_paper_banner("Summarizer")

    if target_paper:
        st.caption("Generate short, medium, or detailed summaries for quick reading and deeper technical review.")
        col_res, col_go = st.columns([3, 2])
        with col_res:
            depth = st.select_slider(
                "Synthesis Resolution Level",
                ["Short", "Medium", "Detailed"],
                value="Medium",
                help="Short: 5-6 sentence summary | Medium: Problem/Method/Results | Detailed: Full section breakdown",
            )
        with col_go:
            st.write("")
            st.write("")
            generate_and_show(
                f"sum|{target_paper.id}|{depth}",
                f"Synthesize {depth} Summary",
                lambda: F.summarize(target_paper.title, target_paper.text, depth),
                icon="⚡",
            )

# ---------------------------------------------------------------- tab 5: neural chat (RAG)
with tab_chat:
    st.subheader("💬 Citation-Grounded RAG Conversational Copilot")
    target_paper = render_active_paper_banner("RAG Chat")

    if target_paper:
        col_scope, col_info, col_clear = st.columns([3, 4, 2])
        with col_scope:
            scope = st.radio(
                "Retrieval Scope",
                ["Active Target Only", "Entire Multi-Paper Library"],
                horizontal=True,
            )
        with col_info:
            target_str = target_paper.title[:38] + "..." if scope == "Active Target Only" else f"All {len(papers)} papers in library"
            st.caption(f"Searching dense vectors for: **{target_str}**")
        with col_clear:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                chat_key = target_paper.id if scope == "Active Target Only" else "__all__"
                st.session_state.chats[chat_key] = []
                st.rerun()

        # Quick Suggested Prompt Pills
        st.markdown("<div class='section-badge'>Suggested Inquiry Prompts:</div>", unsafe_allow_html=True)
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        selected_prompt = None
        with col_p1:
            if st.button("Core Contributions?", use_container_width=True):
                selected_prompt = "What are the primary contributions and novel innovations of this paper?"
        with col_p2:
            if st.button("Method & Architecture?", use_container_width=True):
                selected_prompt = "Explain the exact methodology and model architecture used in this work."
        with col_p3:
            if st.button("Datasets & Benchmarks?", use_container_width=True):
                selected_prompt = "What datasets, benchmarks, and experimental metrics were evaluated?"
        with col_p4:
            if st.button("Limitations & Flaws?", use_container_width=True):
                selected_prompt = "What are the primary limitations, failure cases, and assumptions discussed?"

        chat_key = target_paper.id if scope == "Active Target Only" else "__all__"
        history = st.session_state.chats.setdefault(chat_key, [])

        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("sources"):
                    with st.expander(f"📚 Grounded Context Citations ({len(m['sources'])})"):
                        for s in m["sources"]:
                            st.markdown(s, unsafe_allow_html=True)

        user_input = st.chat_input("Ask any technical question grounded in the retrieved chunks...")
        question_to_ask = selected_prompt or user_input

        if question_to_ask:
            with st.chat_message("user"):
                st.markdown(question_to_ask)

            with st.chat_message("assistant"):
                with st.spinner("Executing dense vector similarity retrieval & Gemini synthesis..."):
                    try:
                        hits = st.session_state.index.search(
                            question_to_ask,
                            k=5,
                            paper_id=target_paper.id if scope == "Active Target Only" else None,
                        )
                        answer = F.answer_question(question_to_ask, hits, history)
                    except Exception as e:  # noqa: BLE001
                        hits, answer = [], f"RAG Query failed: {e}"

                st.markdown(answer)
                sources = [
                    f"""<div class="citation-card">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                            <b>[{i}] {c.paper_title}</b>
                            <span class="tag-badge tag-score">Relevance: {score:.3f}</span>
                        </div>
                        <span style="color: #94a3b8; font-size: 0.78rem;">Vector Chunk #{c.idx + 1}:</span><br>
                        <span style="font-size: 0.85rem; color: #e2e8f0;">{c.text[:300]}...</span>
                    </div>"""
                    for i, (c, score) in enumerate(hits, 1)
                ]
                if sources:
                    with st.expander(f"📚 Grounded Context Citations ({len(sources)})"):
                        for s in sources:
                            st.markdown(s, unsafe_allow_html=True)

            history.append({"role": "user", "content": question_to_ask})
            history.append({"role": "assistant", "content": answer, "sources": sources})
            if selected_prompt:
                st.rerun()

# ---------------------------------------------------------------- tab 7: compare
with tab_cmp:
    st.subheader("📊 Cross-Document Comparative Matrix")
    if len(papers) < 2:
        st.markdown(
            """
            <div class="empty-box">
                <span style="font-size: 2.2rem;">📊</span>
                <h4 style="margin: 8px 0 4px 0; color: #f8fafc;">Comparative Matrix Requires At Least 2 Papers</h4>
                <p style="color: #94a3b8; font-size: 0.88rem; margin: 0 0 14px 0;">
                    Load another paper via ArXiv search, click a demo paper in the sidebar, or upload PDFs below:
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if st.button("🚀 Load Both Benchmark Demo Papers", use_container_width=True):
                add_to_library(DEMO_PAPERS["demo-attention"])
                add_to_library(DEMO_PAPERS["demo-rag"])
                st.rerun()
        with col_c2:
            cmp_up = st.file_uploader(
                "Upload PDFs to compare",
                type=["pdf"],
                accept_multiple_files=True,
                key="cmp_tab_uploader",
                label_visibility="collapsed",
            )
            if cmp_up:
                for f in cmp_up:
                    process_uploaded_pdf(f, "Compare Tab")
                st.rerun()
    else:
        chosen = st.multiselect(
            "Select Papers to Cross-Compare:",
            list(papers.keys()),
            default=list(papers.keys())[:3],
            format_func=lambda i: f"📄 {papers[i].title[:65]}...",
        )
        default_qs = (
            "What problem does it solve?\nWhat method or model is used?\n"
            "What datasets or experiments are used?\nWhat are the main results?\n"
            "What are the limitations?"
        )
        qs_text = st.text_area("Benchmark Dimensions / Research Questions (one per line):", value=default_qs, height=130)
        questions = [q.strip() for q in qs_text.splitlines() if q.strip()]

        col_matrix_btn, _ = st.columns([2, 3])
        with col_matrix_btn:
            run_matrix = st.button("🚀 Generate Comparison Matrix", use_container_width=True)

        if run_matrix and len(chosen) >= 2 and questions:
            with st.spinner("Executing dense retrieval across selected papers & synthesizing matrix..."):
                try:
                    st.session_state.outputs["cmp"] = F.compare_papers(
                        st.session_state.index, [papers[i] for i in chosen], questions
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(f"Comparison failed: {e}")

        df = st.session_state.outputs.get("cmp")
        if df is not None:
            st.markdown("### 📋 Comparative Evaluation Matrix")
            st.dataframe(df, use_container_width=True)
            col_csv, _ = st.columns([2, 5])
            with col_csv:
                st.download_button(
                    "📥 Export Matrix as CSV",
                    df.to_csv().encode("utf-8"),
                    "scholar_comparison_matrix.csv",
                    "text/csv",
                    use_container_width=True,
                )
