"""
frontend/app.py

Streamlit-интерфейс «Фабрики гипотез» (ТЗ v2): ввод целевой проблемы и
ограничений, загрузка документов базы знаний, просмотр 5-этапного разбора
проблемы (domain_description / assumptions_and_context /
contradictions_and_gaps / hypotheses), явный выбор пользователя при
нехватке источников (спекулятивная версия vs. подождать документы),
настраиваемые веса ранжирования с мгновенным пересчётом без повторного
вызова LLM (POST /rerank), карта верификации по каждой гипотезе, фидбэк
эксперта.

Обращается к backend исключительно по HTTP (BACKEND_URL из .env) — никакой
бизнес-логики здесь нет: даже пересчёт весов ранжирования идёт через
/rerank (чистая функция ranking/ranker.py на backend), а не дублируется
формулой во фронтенде.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Фабрика гипотез", layout="wide")


# ---------------------------------------------------------------------------
# Вспомогательные функции обращения к API
# ---------------------------------------------------------------------------

@st.cache_data(ttl=10)
def fetch_health() -> dict | None:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def fetch_sources() -> list[dict]:
    try:
        r = requests.get(f"{BACKEND_URL}/sources", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"Не удалось получить список источников: {e}")
        return []


def upload_source(file, title, source_type, authors, date, language) -> dict | None:
    files = {"file": (file.name, file.getvalue())}
    data = {
        "title": title,
        "source_type": source_type,
        "authors": authors,
        "date": date or "",
        "language": language,
    }
    try:
        r = requests.post(f"{BACKEND_URL}/sources/upload", files=files, data=data, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        detail = getattr(e.response, "text", str(e)) if getattr(e, "response", None) else str(e)
        st.error(f"Ошибка загрузки документа: {detail}")
        return None


def call_generate(payload: dict) -> dict | None:
    try:
        r = requests.post(f"{BACKEND_URL}/generate", json=payload, timeout=180)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        detail = getattr(e.response, "text", str(e)) if getattr(e, "response", None) else str(e)
        st.error(f"Ошибка генерации гипотез: {detail}")
        return None


def call_rerank(hypotheses: list[dict], weights: dict) -> list[dict] | None:
    """ТЗ v2, требование 7: пересчёт порядка без вызова LLM — лёгкий вызов
    ranking/ranker.py на backend (см. POST /rerank)."""
    try:
        r = requests.post(
            f"{BACKEND_URL}/rerank",
            json={"hypotheses": hypotheses, "weights": weights},
            timeout=15,
        )
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        detail = getattr(e.response, "text", str(e)) if getattr(e, "response", None) else str(e)
        st.error(f"Ошибка пересчёта ранжирования: {detail}")
        return None


def call_feedback(hypothesis_id: str, status: str, comment: str, expert_name: str) -> dict | None:
    payload = {
        "hypothesis_id": hypothesis_id,
        "status": status,
        "comment": comment or None,
        "expert_name": expert_name or None,
    }
    try:
        r = requests.post(f"{BACKEND_URL}/feedback", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        detail = getattr(e.response, "text", str(e)) if getattr(e, "response", None) else str(e)
        st.error(f"Ошибка отправки фидбэка: {detail}")
        return None


# ---------------------------------------------------------------------------
# Сайдбар: статус backend + веса ранжирования
# ---------------------------------------------------------------------------

st.sidebar.title("⚙️ Фабрика гипотез")
health = fetch_health()
if health is None:
    st.sidebar.error(f"Backend недоступен по адресу {BACKEND_URL}")
else:
    provider = health.get("llm_provider", "?")
    if provider == "mock":
        st.sidebar.warning(
            "Режим LLM: **mock** — гипотезы демонстрационные, реальный LLM не "
            "подключён (см. README → «Как сменить модель/провайдера»)."
        )
    else:
        st.sidebar.success(f"Режим LLM: **{provider}**")

st.sidebar.subheader("Веса критериев ранжирования")
st.sidebar.caption(
    "Бизнес-эффект — приоритетный критерий по умолчанию (ТЗ, вес 0.40). "
    "Изменение весов мгновенно пересчитывает порядок уже полученных "
    "гипотез — повторный вызов LLM не требуется."
)
w_novelty = st.sidebar.slider("Новизна", 0.0, 1.0, 0.20, 0.05, key="w_novelty")
w_business = st.sidebar.slider("Бизнес-эффект", 0.0, 1.0, 0.40, 0.05, key="w_business")
w_feasibility = st.sidebar.slider("Реализуемость", 0.0, 1.0, 0.25, 0.05, key="w_feasibility")
w_risk = st.sidebar.slider("Риск (штраф)", 0.0, 1.0, 0.15, 0.05, key="w_risk")
top_k = st.sidebar.number_input("Число гипотез (top_k)", min_value=1, max_value=50, value=6)

current_weights = {
    "novelty": w_novelty,
    "business_impact": w_business,
    "feasibility": w_feasibility,
    "risk": w_risk,
}

st.title("Фабрика гипотез")

tab_problem, tab_sources = st.tabs(["🧪 Проблема и гипотезы", "📚 База знаний (документы)"])


# ---------------------------------------------------------------------------
# Вкладка 2: база знаний
# ---------------------------------------------------------------------------

with tab_sources:
    st.subheader("Загрузить документ")
    with st.form("upload_form", clear_on_submit=True):
        up_file = st.file_uploader("Файл (.txt, .md, .pdf, .docx, .csv)")
        col1, col2 = st.columns(2)
        with col1:
            up_title = st.text_input("Название документа")
            up_source_type = st.selectbox(
                "Тип источника", ["article", "patent", "report", "experiment_data"]
            )
            up_language = st.text_input(
                "Язык (код ru/en/zh, опционально)",
                value="",
                help="Если оставить пустым — язык определяется автоматически по тексту документа.",
            )
        with col2:
            up_authors = st.text_input("Авторы (через запятую)")
            up_date = st.text_input("Дата (YYYY-MM-DD, опционально)")
        submitted = st.form_submit_button("Загрузить в базу знаний")
        if submitted:
            if up_file is None or not up_title:
                st.warning("Укажите файл и название документа")
            else:
                result = upload_source(
                    up_file, up_title, up_source_type, up_authors, up_date, up_language
                )
                if result:
                    st.success(
                        f"Документ «{result['title']}» загружен и проиндексирован "
                        f"(язык: {result['language']})"
                    )

    st.subheader("Источники в базе знаний")
    sources = fetch_sources()
    if sources:
        st.dataframe(
            [
                {
                    "Название": s["title"],
                    "Тип": s["source_type"],
                    "Язык": s["language"],
                    "Доверие": round(s["trust_weight"], 2),
                    "Дата": s.get("date") or "",
                }
                for s in sources
            ],
            use_container_width=True,
        )
    else:
        st.info("Пока нет загруженных документов")


# ---------------------------------------------------------------------------
# Вкладка 1: проблема + гипотезы
# ---------------------------------------------------------------------------

with tab_problem:
    st.subheader("Целевая проблема")
    with st.form("problem_form"):
        raw_text = st.text_area(
            "Опишите задачу свободным текстом",
            placeholder="Например: нужно повысить жаропрочность лопаток турбины на 15%...",
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            target_property = st.text_input("Целевое свойство", placeholder="жаропрочность")
            target_value = st.text_input("Целевая величина (опц.)", placeholder="+15%")
        with col2:
            target_object = st.text_input("Объект оптимизации", placeholder="жаропрочный сплав")
            domain = st.text_input(
                "Предметная область (опц.)", placeholder="металлургия / химия"
            )
        with col3:
            direction = st.selectbox("Направление", ["increase", "decrease", "stabilize"])

        constraint_text = st.text_area("Ограничения свободным текстом (опц.)")
        col4, col5 = st.columns(2)
        with col4:
            available_materials = st.text_input("Доступные материалы (через запятую)")
            equipment = st.text_input("Доступное оборудование (через запятую)")
        with col5:
            budget = st.text_input("Бюджет (свободная форма)")
            regulatory = st.text_input("Нормативные требования (через запятую)")
        excluded_directions = st.text_input("Исключённые направления (через запятую)")

        generate_clicked = st.form_submit_button("🚀 Сгенерировать гипотезы")

    def _split(s: str) -> list[str]:
        return [x.strip() for x in s.split(",") if x.strip()]

    def _build_payload(allow_speculative: bool) -> dict:
        return {
            "problem": {
                "raw_text": raw_text,
                "target_property": target_property,
                "target_object": target_object,
                "direction": direction,
                "target_value": target_value or None,
                "constraint_text": constraint_text or None,
                "domain": domain or None,
                "constraints": {
                    "available_materials": _split(available_materials),
                    "budget": budget or None,
                    "equipment": _split(equipment),
                    "regulatory": _split(regulatory),
                    "excluded_directions": _split(excluded_directions),
                },
            },
            "weights": current_weights,
            "top_k_hypotheses": int(top_k),
            "allow_speculative": allow_speculative,
        }

    if generate_clicked:
        if not (raw_text and target_property and target_object):
            st.warning("Заполните хотя бы: описание проблемы, целевое свойство и объект")
        else:
            payload = _build_payload(allow_speculative=False)
            with st.spinner("Анализируем источники и генерируем гипотезы..."):
                response = call_generate(payload)
            if response:
                st.session_state["last_response"] = response
                st.session_state["last_payload"] = payload
                st.session_state["last_weights_used"] = dict(current_weights)
                st.session_state["sources_by_id"] = {s["id"]: s for s in fetch_sources()}
                st.session_state["declined_speculative"] = False

    response = st.session_state.get("last_response")

    # -----------------------------------------------------------------
    # Мгновенный пересчёт ранжирования при изменении весов в сайдбаре
    # (ТЗ v2, требование 7) — без обращения к LLM.
    # -----------------------------------------------------------------
    if response and response.get("hypotheses"):
        if st.session_state.get("last_weights_used") != current_weights:
            reranked = call_rerank(response["hypotheses"], current_weights)
            if reranked is not None:
                response["hypotheses"] = reranked
                st.session_state["last_response"] = response
                st.session_state["last_weights_used"] = dict(current_weights)

    if response:
        for warning in response.get("warnings", []):
            st.warning(warning)

        # ---------------------------------------------------------------
        # Недостаток источников: явный выбор пользователя (ТЗ v2, требование 6)
        # ---------------------------------------------------------------
        if (
            not response.get("sufficient_sources", True)
            and not response.get("hypotheses")
            and not st.session_state.get("declined_speculative")
        ):
            st.info(
                "Найдено недостаточно релевантных источников для уверенного "
                "ответа. Выберите, как поступить:"
            )
            choice_col1, choice_col2 = st.columns(2)
            if choice_col1.button("🔮 Сгенерировать спекулятивную версию (без источников)"):
                last_payload = st.session_state.get("last_payload")
                if last_payload:
                    spec_payload = dict(last_payload)
                    spec_payload["allow_speculative"] = True
                    with st.spinner("Генерируем спекулятивную версию..."):
                        spec_response = call_generate(spec_payload)
                    if spec_response:
                        st.session_state["last_response"] = spec_response
                        st.session_state["last_payload"] = spec_payload
                        st.session_state["last_weights_used"] = dict(current_weights)
                        st.rerun()
            if choice_col2.button("📚 Подожду — сначала добавлю документы"):
                st.session_state["declined_speculative"] = True
                st.rerun()

        if response.get("declined_speculative") or st.session_state.get("declined_speculative"):
            st.info(
                "Хорошо. Загрузите дополнительные документы во вкладке "
                "«📚 База знаний» и запустите генерацию снова."
            )

        # ---------------------------------------------------------------
        # Этапы 2-4 мыслительного процесса эксперта (ТЗ v2, раздел 3d)
        # ---------------------------------------------------------------
        if response.get("domain_description"):
            with st.expander("🧭 Анализ предметной области", expanded=False):
                st.markdown(response["domain_description"])

        if response.get("assumptions_and_context"):
            with st.expander("📌 Допущения и контекст", expanded=False):
                for a in response["assumptions_and_context"]:
                    st.markdown(f"- {a}")

        if response.get("contradictions_and_gaps"):
            with st.expander("⚡ Противоречия и пробелы в источниках", expanded=False):
                for cg in response["contradictions_and_gaps"]:
                    kind = "Противоречие" if cg["type"] == "contradiction" else "Пробел"
                    st.markdown(f"**{kind}:** {cg['description']}")

        sources_by_id = st.session_state.get("sources_by_id", {})
        if response.get("hypotheses"):
            st.subheader(f"Ранжированные гипотезы ({len(response['hypotheses'])})")

        for i, h in enumerate(response.get("hypotheses", []), start=1):
            is_speculative = h.get("hypothesis_type") == "speculative"
            status_emoji = {"pending": "⏳", "confirmed": "✅", "rejected": "❌"}.get(
                h["feedback_status"], ""
            )
            title_prefix = "🔮 СПЕКУЛЯТИВНАЯ — " if is_speculative else ""
            with st.expander(
                f"{i}. {status_emoji} {title_prefix}{h['text'][:110]}"
                f"  —  скор {h['final_rank_score']:.1f}/10, "
                f"неопределённость {h['uncertainty']:.0%}",
                expanded=(i <= 2),
            ):
                if is_speculative:
                    st.warning(
                        "⚠️ Гипотеза сформирована БЕЗ опоры на источники базы знаний "
                        "(сгенерирована по явному запросу пользователя при нехватке "
                        "релевантной литературы). Требует особой осторожности при "
                        "интерпретации и обязательной последующей проверки."
                    )

                st.markdown(f"**Гипотеза:** {h['text']}")
                st.markdown(f"**Механизм:** {h['mechanism']}")
                if h["assumptions"]:
                    st.markdown("**Допущения:**")
                    for a in h["assumptions"]:
                        st.markdown(f"- {a}")
                st.markdown(f"**Обоснование:** {h['justification']}")

                cited_titles = [
                    sources_by_id[str(sid)]["title"]
                    for sid in h["cited_source_ids"]
                    if str(sid) in sources_by_id
                ]
                if cited_titles:
                    st.caption("Источники: " + "; ".join(cited_titles))
                elif not is_speculative:
                    st.caption("⚠️ Источники не указаны")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Новизна", f"{h['score_novelty']:.1f}")
                m2.metric("Бизнес-эффект", f"{h['score_business_impact']:.1f}")
                m3.metric("Реализуемость", f"{h['score_feasibility']:.1f}")
                m4.metric("Риск", f"{h['score_risk']:.1f}")

                verification_plan = h.get("verification_plan") or []
                if verification_plan:
                    st.markdown("**Карта верификации:**")
                    for step in verification_plan:
                        st.markdown(
                            f"{step['step_number']}. {step['description']}"
                        )
                        if step.get("required_resources"):
                            st.caption(
                                "Требуются: " + ", ".join(step["required_resources"])
                            )
                        st.caption(
                            f"✅ Подтверждение: {step['success_criteria']}  |  "
                            f"❌ Опровержение: {step['failure_criteria']}"
                        )
                elif h.get("verification_recommendation"):
                    st.info(f"Рекомендация по верификации: {h['verification_recommendation']}")

                st.markdown("**Обратная связь эксперта:**")
                fb_col1, fb_col2, fb_col3 = st.columns([2, 1, 1])
                comment = fb_col1.text_input(
                    "Комментарий", key=f"comment_{h['id']}", label_visibility="collapsed",
                    placeholder="Комментарий эксперта (опционально)",
                )
                if fb_col2.button("✅ Подтвердить", key=f"confirm_{h['id']}"):
                    updated = call_feedback(h["id"], "confirmed", comment, "expert")
                    if updated:
                        h_index = response["hypotheses"].index(h)
                        response["hypotheses"][h_index] = updated
                        st.session_state["last_response"] = response
                        st.rerun()
                if fb_col3.button("❌ Отклонить", key=f"reject_{h['id']}"):
                    updated = call_feedback(h["id"], "rejected", comment, "expert")
                    if updated:
                        h_index = response["hypotheses"].index(h)
                        response["hypotheses"][h_index] = updated
                        st.session_state["last_response"] = response
                        st.rerun()
    else:
        st.info("Заполните форму выше и нажмите «Сгенерировать гипотезы»")
