# TON Wallet V4R2 Vanity (CUDA)

Иислопный GPU-генератор vanity-адресов для `TON Wallet V4R2`.

Думаю понятно для чего еще это можно использовать. Приму в дар процент от профита 😇.

Программа массово генерирует ключи на видеокарте (CUDA) и ищет адрес, который соответствует заданному шаблону:
- префикс после `UQ` в `user-friendly` адресе (non-bounceable),
- и/или суффикс в конце `user-friendly` адреса.

Подходит для быстрого подбора адресов вида `UQABC...` или `UQABC...xyz`.

## Пример результата

Ниже скриншот типичного вывода программы:

![Пример результата работы](imgg.png)

## Что умеет программа

- Full-GPU: генерация ключей туда сюда и проверка совпадений на GPU что в тысячи раз быстрее чем на CPU.
- Поиск по префиксу после `UQ`.
- Комбинированный поиск (префикс + суффикс одновременно).
- Проверка производительности (`--benchmark`).
- Прогресс-логи каждые `N` миллионов попыток.
- Сохранение найденного результата в файл.

## Требования

- NVIDIA GPU с поддержкой CUDA.
- CUDA Toolkit.
- OpenSSL dev (`libcrypto`).
- C++17 компилятор.
- CMake 3.24+.

## Сборка

### Вариант 1: CMake (рекомендуется)

```bash
cmake -S . -B build
cmake --build build -j
```

Бинарный файл: `build/ton_vanity_v4r2`

Если появляется ошибка вида:
`the provided PTX was compiled with an unsupported toolchain`,
соберите с явным указанием архитектуры GPU (для RTX 5070 обычно `sm_120`):

```bash
cmake -S . -B build -DTON_CUDA_SM=120
cmake --build build -j
```

### Вариант 2: NVCC напрямую

```bash
nvcc -std=c++17 -O3 -Xcompiler -Wall -arch=compute_120 -code=sm_120 -o ton_vanity_v4r2 src/main.cu -lcrypto
```

## Использование

### 1) Поиск по префиксу после `UQ`

```bash
./ton_vanity_v4r2 --prefix ABC --batch-size 65536 --progress-million 100
```

### 2) Поиск по префиксу и суффиксу одновременно

```bash
./ton_vanity_v4r2 --prefix ABC --suffix z9_ --batch-size 65536 --progress-million 100
```

### 3) Бенчмарк (без остановки на совпадении)

```bash
./ton_vanity_v4r2 --benchmark --benchmark-seconds 10 --batch-size 65536
```

## Параметры запуска

- `--prefix <str>`: префикс после `UQ`, символы только из `[A-Za-z0-9_-]`.
- `--suffix <str>`: суффикс в конце `user-friendly` адреса, `[A-Za-z0-9_-]`.
- `--benchmark`: режим бенчмарка.
- `--benchmark-seconds <n>`: длительность бенчмарка (по умолчанию `10`).
- `--batch-size <n>`: размер батча для GPU (по умолчанию `65536`).
- `--progress-million <n>`: выводить прогресс каждые `N` миллионов попыток (по умолчанию `1`).
- `--output <file>`: файл для сохранения найденного кошелька (по умолчанию `found_wallet_v4r2.txt`).

## Что выводится при успешном совпадении

- `seed_bytes_hex`
- `private_key_hex (64 bytes = seed || publicKey)`
- `public_key_hex`
- `raw_address` (`workchain:hash`)
- `user_friendly`
- `search_time_sec`
- `speed_addr_per_sec`

Эти же данные сохраняются в файл, указанный через `--output`.

[Простейший скрипт для переводов с таких адресов](https://github.com/dmnptw/SimpleTonSenderPrivatekey)

## Проверенная конфигурация и производительность

Программа тестировалась в конфигурации:

- OS: `Ubuntu 24.04.4`
- GPU: `NVIDIA GeForce RTX 5070`
- CUDA Version: `13.1`

В этой конфигурации была получена скорость:

- `speed=24297179 addr/s`

Это позволяло подбирать адреса с 6 кастомными символами в среднем примерно за `100 секунд`.


## Donate

Отправить шекели:

`TON: UQB8dwvBFhMzK0kfaICOmol9L5kRMQAX71ktahwadr3s8888`
