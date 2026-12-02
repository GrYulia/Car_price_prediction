import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt


PROJECT_DIR = Path(__file__).parent
MODEL_PATH = PROJECT_DIR / "model.pickle"
EDA_PATH = PROJECT_DIR / "eda_data.csv"


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def prepare_features(car, saved):
    car = car.fillna(saved["medians"])
    car[["engine", "seats"]] = car[["engine", "seats"]].astype(int)

    # Выделяем марку, пока в name ещё записано исходное название
    brand = car["name"].str.split().str[0].to_frame("brand")
    brand_encoded = saved["brand_encoder"].transform(brand)

    car["name"] = saved["name_encoder"].transform(car[["name"]])["name"]

    category_columns = saved["category_columns"]
    categories_encoded = saved["category_encoder"].transform(
        car[category_columns]
    )

    car["power_per_liter"] = car["max_power"] / (car["engine"] / 1000)
    car["year_squared"] = (car["year"] - saved["mean_year"]) ** 2

    features = pd.concat(
        [car.drop(columns=category_columns), categories_encoded, brand_encoded],
        axis=1,
    )
    return features[saved["feature_columns"]]


st.title("Прогноз цены подержанного автомобиля")

if not MODEL_PATH.is_file():
    st.error("Положи model.pickle в ту же папку, где находится app.py.")
    st.stop()

saved = load_model()

# Для списков берём категории, которые встречались при обучении
choices = dict(
    zip(saved["category_columns"], saved["category_encoder"].categories_)
)

prediction_tab, eda_tab, coefficients_tab = st.tabs(
    ["Прогноз", "Анализ данных", "Коэффициенты"]
)

with prediction_tab:
    with st.form("car_form"):
        name = st.selectbox(
            "Название автомобиля",
            options=sorted(saved["name_encoder"].categories_[0]),
            index=None,
            placeholder="Начни вводить марку или модель",
        )

        left, right = st.columns(2)

        with left:
            year = st.number_input("Год выпуска", min_value=1900, value=2015)
            km_driven = st.number_input("Пробег, км", min_value=0, value=70_000)
            fuel = st.selectbox("Тип топлива", choices["fuel"])
            seller_type = st.selectbox("Тип продавца", choices["seller_type"])
            transmission = st.selectbox("Коробка передач", choices["transmission"])
            owner = st.selectbox("Категория владельца", choices["owner"])

        with right:
            mileage = st.number_input(
                "Топливная экономичность, км/л или км/кг",
                min_value=0.0,
                value=19.0,
                help="Км/л для жидкого топлива, км/кг для газового.",
            )
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
            max_power = st.number_input("Мощность, bhp", min_value=0.0, value=82.0)
            torque = st.number_input("Крутящий момент, Н·м", min_value=0.0, value=160.0)
            max_torque_rpm = st.number_input(
                "Обороты при максимальном моменте, об/мин",
                min_value=1,
                value=3000,
            )
            seats = st.selectbox("Количество мест", choices["seats"])

        submitted = st.form_submit_button("Рассчитать цену")

    if submitted:
        if not name.strip():
            st.error("Введи полное название автомобиля.")
        else:
            car = pd.DataFrame([{
                "name": name.strip(),
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "seats": seats,
                "max_torque_rpm": max_torque_rpm,
            }])

            features = prepare_features(car, saved)
            price = saved["model"].predict(features)[0]

            st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))
            st.caption("Цена показана в единицах исходного датасета.")

with eda_tab:
    if EDA_PATH.is_file():
        eda = pd.read_csv(EDA_PATH)

        st.subheader("Распределение цен автомобилей")

        price_bins = pd.cut(eda["selling_price"], bins=20)
        counts = price_bins.value_counts(sort=False)

        histogram_data = pd.DataFrame({
            "price_from": [interval.left for interval in counts.index],
            "price_to": [interval.right for interval in counts.index],
            "count": counts.to_numpy(),
        })

        histogram_data = histogram_data.sort_values("price_from")
        histogram_data["interval"] = [
            f"{left / 1_000_000:.2f}–{right / 1_000_000:.2f}"
            for left, right in zip(
                histogram_data["price_from"], histogram_data["price_to"]
            )
        ]

        histogram = alt.Chart(histogram_data).mark_bar(orient="vertical").encode(
            x=alt.X(
                "interval:O",
                title="Цена продажи, млн",
                sort=histogram_data["interval"].tolist(),
                axis=alt.Axis(labelAngle=-45),
            ),
            y=alt.Y("count:Q", title="Количество объявлений"),
            tooltip=[
                alt.Tooltip("price_from:Q", title="Цена от", format=",.0f"),
                alt.Tooltip("price_to:Q", title="Цена до", format=",.0f"),
                alt.Tooltip("count:Q", title="Количество объявлений", format="d"),
            ],
        )

        st.altair_chart(histogram)

        st.subheader("Связь между признаками")

        feature_labels = {
            "year": "Год выпуска",
            "selling_price": "Цена продажи",
            "km_driven": "Пробег, км",
            "mileage": "Топливная экономичность",
            "engine": "Объём двигателя, см³",
            "max_power": "Мощность, bhp",
            "torque": "Крутящий момент, Н·м",
            "max_torque_rpm": "Обороты при максимальном моменте, об/мин",
        }

        x_selector, y_selector = st.columns(2)

        with x_selector:
            x_feature = st.selectbox(
                "Горизонтальная ось (X)",
                options=list(feature_labels),
                format_func=feature_labels.get,
            )

        y_options = [column for column in feature_labels if column != x_feature]
        with y_selector:
            y_feature = st.selectbox(
                "Вертикальная ось (Y)",
                options=y_options,
                index=y_options.index("selling_price") if "selling_price" in y_options else 0,
                format_func=feature_labels.get,
            )

        scatter_data = eda[[x_feature, y_feature]].dropna()

        if len(scatter_data) > 5000:
            scatter_data = scatter_data.sample(n=5000, random_state=42)
            st.caption("Показано 5 000 случайно выбранных объявлений.")

        chart = alt.Chart(scatter_data).mark_circle(size=30, opacity=0.35).encode(
            x=alt.X(
                f"{x_feature}:Q",
                title=feature_labels[x_feature],
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="d" if x_feature == "year" else "~s"),
            ),
            y=alt.Y(
                f"{y_feature}:Q",
                title=feature_labels[y_feature],
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="d" if y_feature == "year" else "~s"),
            ),
            tooltip=[
                alt.Tooltip(f"{x_feature}:Q", title=feature_labels[x_feature]),
                alt.Tooltip(f"{y_feature}:Q", title=feature_labels[y_feature]),
            ],
        )

        st.altair_chart(chart)
    else:
        st.info("Добавь eda_data.csv рядом с app.py, чтобы появились графики.")

with coefficients_tab:
    st.subheader("Коэффициенты Ridge")

    coefficients = pd.Series(
        saved["model"].coef_,
        index=saved["feature_columns"],
        name="Коэффициент",
    )
    mode = st.radio(
        "Какие коэффициенты показать?",
        ["С учётом масштаба", "Исходные"],
        horizontal=True,
    )

    if mode == "С учётом масштаба":
        plot_coefficients = coefficients * saved["feature_scales"]
        explanation = (
            "Столбец показывает, на сколько меняется прогноз цены при "
            "увеличении признака на одно стандартное отклонение, "
            "при прочих равных."
        )
    else:
        plot_coefficients = coefficients.copy()
        explanation = (
            "Столбец показывает, на сколько меняется прогноз цены при "
            "увеличении признака на одну единицу, при прочих равных. "
            "Например, для пробега это один километр. "
            "У разных признаков разные единицы измерения."
        )

    plot_coefficients.name = "Изменение прогнозной цены"
    top_features = plot_coefficients.abs().nlargest(30).index

    st.bar_chart(plot_coefficients.loc[top_features])
    st.caption(explanation)