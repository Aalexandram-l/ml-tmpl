from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. Настройки приложения
# ============================================================

st.set_page_config(
    page_title="Система машинного обучения",
    page_icon="📊",
    layout="wide",
)

APP_TITLE = "Система машинного обучения"
MODEL_PATH = Path("model_results/best_model.joblib")
METADATA_PATH = Path("prepared_data/metadata.json")

# Настройте эти параметры под свой датасет.
TASK_TYPE = "classification"  # "classification" или "regression"
ID_COLUMN = "subj_id"          # Укажите столбец ID или None, если его нет.

# Если модель обучалась на определённом наборе признаков,
# их названия можно указать здесь. Иначе приложение попробует
# получить их из metadata.json.
EXPECTED_FEATURES = None


# ============================================================
# 2. Загрузка модели и метаданных
# ============================================================

@st.cache_resource
def load_model():
    """Загружает обученную модель, сохранённую в формате joblib."""
    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:
        st.error(f"Не удалось загрузить модель: {error}")
        return None


@st.cache_data
def load_metadata():
    """Загружает описание модели и признаков."""
    if not METADATA_PATH.exists():
        return {}

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


model = load_model()
metadata = load_metadata()


def get_expected_features():
    """Возвращает список признаков, ожидаемых моделью."""
    if EXPECTED_FEATURES:
        return EXPECTED_FEATURES

    features = metadata.get("feature_columns")
    if features:
        return features

    return None


# ============================================================
# 3. Подготовка данных и получение предсказаний
# ============================================================

def prepare_features(data: pd.DataFrame):
    """Отделяет идентификатор и оставляет признаки для модели."""
    data = data.copy()

    if ID_COLUMN and ID_COLUMN in data.columns:
        identifiers = data[ID_COLUMN].copy()
        features = data.drop(columns=[ID_COLUMN])
    else:
        identifiers = pd.Series(
            np.arange(1, len(data) + 1),
            name="subj_id",
        )
        features = data.copy()

    expected_features = get_expected_features()

    if expected_features:
        missing_columns = [
            column for column in expected_features
            if column not in features.columns
        ]

        if missing_columns:
            raise ValueError(
                "В загруженном файле отсутствуют признаки: "
                + ", ".join(missing_columns)
            )

        features = features[expected_features]

    return identifiers, features


def predict_data(data: pd.DataFrame):
    """Формирует итоговый DataFrame с ID и предсказаниями."""
    identifiers, features = prepare_features(data)

    if model is None:
        # Демонстрационная заглушка: замените её реальной моделью.
        predictions = np.zeros(len(features), dtype=int)
        prediction_note = (
            "Модель не найдена. Показаны демонстрационные "
            "предсказания-заглушки."
        )
    else:
        predictions = model.predict(features)
        prediction_note = "Предсказания рассчитаны обученной моделью."

    result = pd.DataFrame({
        "subj_id": identifiers.to_numpy(),
        "predict": predictions,
    })

    return result, prediction_note


# ============================================================
# 4. Боковое меню
# ============================================================

st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите раздел:",
    [
        "Главная",
        "Получение предсказаний",
        "Информация о модели",
    ],
)


# ============================================================
# 5. Главная страница
# ============================================================

if page == "Главная":
    st.title(APP_TITLE)
    st.write(
        "Приложение предназначено для загрузки набора данных "
        "и получения результатов работы модели машинного обучения."
    )

    st.subheader("Возможности приложения")
    st.markdown(
        """
        - загрузка данных в формате CSV;
        - получение предсказаний модели;
        - просмотр и скачивание результатов;
        - просмотр информации об используемой модели.
        """
    )

    if model is None:
        st.warning(
            "Файл модели не найден. Для демонстрации будет использована "
            "заглушка. Сохраните обученную модель в "
            "`model_results/best_model.joblib`."
        )
    else:
        st.success("Обученная модель успешно загружена.")


# ============================================================
# 6. Страница получения предсказаний
# ============================================================

elif page == "Получение предсказаний":
    st.title("Получение предсказаний")
    st.write("Загрузите CSV-файл с данными для обработки.")

    uploaded_file = st.file_uploader(
        "Выберите CSV-файл",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            input_data = pd.read_csv(uploaded_file)

            st.subheader("Загруженные данные")
            st.dataframe(input_data.head(10), use_container_width=True)

            st.write(f"Количество строк: {len(input_data)}")
            st.write(f"Количество столбцов: {len(input_data.columns)}")

            if st.button("Получить предсказания", type="primary"):
                try:
                    result, note = predict_data(input_data)

                    st.success(note)
                    st.subheader("Результаты")
                    st.dataframe(result, use_container_width=True)

                    csv_data = result.to_csv(
                        index=False,
                        encoding="utf-8-sig",
                    )

                    st.download_button(
                        label="Скачать результат CSV",
                        data=csv_data,
                        file_name="predictions.csv",
                        mime="text/csv",
                    )

                except Exception as error:
                    st.error(f"Ошибка при получении предсказаний: {error}")

        except Exception as error:
            st.error(f"Не удалось прочитать CSV-файл: {error}")


# ============================================================
# 7. Страница информации о модели и данных
# ============================================================

elif page == "Информация о модели":
    st.title("Информация о модели и данных")

    st.subheader("Параметры приложения")
    st.write(f"Тип задачи: **{TASK_TYPE}**")
    st.write(f"Столбец идентификатора: **{ID_COLUMN or 'не используется'}**")

    st.subheader("Состояние модели")
    if model is None:
        st.warning("Обученная модель не загружена.")
    else:
        st.success("Модель загружена и готова к работе.")
        st.write(f"Класс модели: `{type(model).__name__}`")

    st.subheader("Метаданные")
    if metadata:
        st.json(metadata)
    else:
        st.info(
            "Файл metadata.json не найден или не содержит данных. "
            "При необходимости добавьте описание набора данных "
            "и список признаков в prepared_data/metadata.json."
        )

    st.caption(
        "Перед использованием приложения проверьте пути к файлам, "
        "тип задачи, название столбца ID и соответствие признаков "
        "обученной модели загружаемому CSV-файлу."
    )
