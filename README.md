## HH Salary Prediction with Neural Network & MLflow

Проект предсказания зарплат по данным hh.ru с использованием полносвязной нейросети (FCN) и трекингом экспериментов в MLflow.

## Установка зависимостей
```bash
pip install -r requirements.txt
```

## Обучение модели
```bash
cd regression
python train_nn.py --x-data ../x_data.npy --y-data ../y_data.npy --fio your_lastname_firstname --epochs 50 --batch-size 128
```
Параметр `--fio` (латиница) формирует имя модели в MLflow: `<fio>_FCN`.  
Все эксперименты логируются на сервер `http://kamnsv.com:55000/` в эксперимент **LIne Regression HH**.





