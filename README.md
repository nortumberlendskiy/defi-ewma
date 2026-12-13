# DeFi strategy ewma basis trading

strategy.pdf - основное описание стратегии

Исследовательское расширение [Fractal DeFi](https://github.com/Logarithm-Labs/fractal-defi) для управления обеспечением дельта-нейтральной spot–perpetual стратегии. Вместо постоянных порогов плеча используются пороги, рассчитанные по аналитической вероятности ликвидации и EWMA-волатильности. 
## Установка

Python 3.10–3.13. Проект и Fractal располагаются рядом:

```text
workspace/
├── fractal-defi/
└── defi-ewma/
```

Fractal 1.4.0 должен быть установлен. Затем из каталога проекта defi-ewma нужно выполнить:
```bash
source ../fractal-defi/.venv/bin/activate
python -m pip install -r requirements.txt
```
## Запуск

```bash
python grid_search.py
python plot_results.py
xdg-open results/plots/
```

Первый скрипт получает часовые цены perpetual и funding rates через Binance loaders Fractal, запускает Original (basic strategy fractal) и EWMA стратегию. Результаты сохраняются в `results/grid/`. Второй скрипт строит 20 графиков из результатов и записывает их в `results/plots/`.
### Посмотреть сохранённые результаты

В архиве уже есть восемь рассчитанных траекторий и графики. Для их просмотра не требуется доступ к Binance или повторный бэктест:

```bash
xdg-open results/plots/comparison_equity.png
xdg-open results/plots/comparison_final_equity.png
xdg-open results/plots/comparison.csv
```

Чтобы заново построить графики без Fractal, достаточно установить зависимости из `requirements.txt` и выполнить `python plot_results.py`.
## Структура проекта

| Файл               | Назначение                                                                                          |
| ------------------ | --------------------------------------------------------------------------------------------------- |
| `market.py`        | Получение цен и funding через Fractal                                                               |
| `volatility.py`    | Оценка условной дисперсии EWMA и годовой волатильности без использования будущих цен.               |
| `risk.py`          | Численное решение задачи на минимальное обеспечение.                                                |
| `strategy.py`      | Класс `AdaptiveBasis`, наследующий `HyperliquidBasis` и обновляющий пороги плеча перед `predict()`. |
| `grid_search.py`   | Формирование наблюдений, перебор гиперпараметров, расчёт и сохранение метрик.                       |
| `plot_results.py`  | Построение графиков портфелей, риска и сравнительных метрик.                                        |
| `requirements.txt` | Зависимости исследовательского кода; Fractal устанавливается отдельно.                              |
| `results/grid/`    | Полные CSV бэктестов, настройки и метрики.                                                          |
| `results/plots/`   | Графики и сравнительная таблица.                                                                    |
