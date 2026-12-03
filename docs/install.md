# Установка

## Требования

- Python [3.10+]
- Желательно GPU NVIDIA с CUDA (на CPU анализ медленный)
- Windows / [Linux / macOS]

## Шаги

```bash
git clone https://github.com/julliqqx/Project_PIS.git
cd [repo]
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### PyTorch с GPU

Для CUDA установите torch по инструкции на https://pytorch.org
(выберите свою версию CUDA) до или вместо `pip install torch`.

## Файл модели

Убедитесь, что `models/best.pt` существует.

## Проверка

```bash
python src/pitstop_app.py
```

В левой панели должно быть «Работает на: GPU (CUDA)» и статус «Модель готова».  
