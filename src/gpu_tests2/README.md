# gpu_tests2 — модуль измерения задержек между GPU на C

Переписанный на C модуль `src/gpu_tests` (C++). Ключи командной строки, формат вывода (`.txt`, `raw/*.raw`,
`*.sprobe`, `*.scpu`), режимы и методика (`--order random`, `--prespin-sec`, `--probe`) — те же.
Скрипты обработки gpu_tests (`analysis/`) читают его результаты без изменений.

## Чем отличается от gpu_tests

1. **Язык — C (gnu11)**, как остальной clustbench (`src/network_test`). Вместо `std::string`,
   `std::vector`, классов буферов — массивы, `snprintf`, явное освобождение памяти.
2. **Среда host задаётся настройками UCX, а не кодом программы.**
   - gpu_tests: программа сама копирует сообщение целиком GPU → RAM (`cudaMemcpy`), передаёт буфер в RAM
     через MPI и копирует RAM → GPU; внутри узла — через общий буфер в RAM без MPI.
   - gpu_tests2: буферы в памяти GPU, как в custom, отдаются MPI. UCX запрещены прямые пути:
     ```
     UCX_TLS=cuda_copy,<ib>,cma,sm,self   # без cuda_ipc
     UCX_IB_GPU_DIRECT_RDMA=n              # без GPUDirect RDMA
     UCX_RNDV_FRAG_MEM_TYPE(S)=host        # промежуточные буферы передачи частями — в RAM
     UCX_NET_DEVICES=<ближайший к GPU IB>  # как в custom
     ```
     UCX сам копирует через RAM (`cuda_copy`), большие сообщения — частями, совмещая копирование с передачей
     (pipeline). Поэтому **host gpu_tests2 и host gpu_tests — разные среды**: на больших сообщениях первая,
     скорее всего, быстрее. Сравнивать данные host между модулями нельзя; в шапке результатов строки
     `Implementation: C (gpu_tests2)` и `Host staging: ucx`.
   - Имя переменной для типа памяти промежуточных буферов в разных версиях UCX разное (с 1.18 по умолчанию
     они в VRAM). `build/build.sh` берёт его из `ucx_info -c` той сборки UCX, с которой собирается
     программа, и печатает; если не нашёл — предупреждение при сборке и в шапке результатов.
     На кластере (UCX 1.22.0, сборка 28.11.2026): `UCX_RNDV_FRAG_MEM_TYPES`, по умолчанию `host,cuda`;
     в host программа выставляет `host`.
3. **Нужна CUDA-aware MPI.** Прежний запасной путь «MPI без CUDA → копировать через RAM» убран: буферы всегда
   в памяти GPU, без поддержки CUDA программа завершается с ошибкой.
4. **`--sys-via-host` остался копированием силами программы** (общий буфер узла в RAM): он касается только
   пар GPU разных процессоров, а переменные UCX действуют на весь процесс сразу.
5. **Одновременные режимы** проще: копирования через RAM в коде больше нет ни в одной среде.
6. **Случайный порядок** пар и раундов — свой генератор (splitmix64 + Фишер — Йейтс) вместо `std::mt19937`:
   с тем же `--seed` порядок другой, чем в gpu_tests, статистически равноценный. Порядок строк в тесте L3
   (`--probe`) тоже другой — абсолютные значения теста сравнивать между модулями осторожно.

Что не изменилось и почему результаты custom и default должны совпасть с gpu_tests: между отметками
`MPI_Wtime()` стоят те же вызовы — синхронизация пары, `MPI_Send`/`MPI_Recv` (или `Isend`/`Irecv` + `Wait`)
и `cudaDeviceSynchronize` у получателя. Синхронизация устройства теперь стоит и в host (буфер в VRAM:
`cuda_copy` UCX может завершить MPI раньше копии).

## Сборка и запуск

Модуль полностью автономен: скрипты сборки Open MPI и UCX (`build/build_ucx.sh`, `build/build_openmpi.sh`),
настройки (`config.sh`), `task.sbatch`, `paths/`, `experiments/` и `analysis/` находятся внутри `gpu_tests2`.

```
bash build/build_ucx.sh                # один раз: UCX в ~/opt
bash build/build_openmpi.sh            # один раз: Open MPI с UCX, CUDA и правкой pml ucx
bash build/build.sh                    # программа gpu_benchmark здесь (версия UCX выводится при сборке и в шапке замеров)
bash analysis/py.sh                    # один раз: .venv с зависимостями обработки
bash submit.sh task.sbatch host_proto  # таблицы протоколов UCX в host и custom (см. experiments/host_proto.conf)
bash submit.sh task.sbatch main        # основной эксперимент (experiments/main.conf)
bash analysis/results.sh               # теплокарты и NetCDF по results/
```

> На кластере ФИЦ ИУ РАН действует лимит Slurm `AssocMaxSubmitJobLimit`: не более **6 заданий**
> одного пользователя в очереди/работе одновременно. Если нужно поставить две серии по 4 задания,
> ставьте вторую серию после завершения первых двух заданий.

## Структура и описание файлов

### Корень (`src/gpu_tests2/`)
- `Makefile` — сборка бинарника `gpu2` из `src/*.c` через `mpicc` с CUDA.
- `config.sh` — настройки кластера: раздел Slurm (`PARTITION`), версии и пути к UCX, Open MPI, CUDA и имя программы (`GPU_BIN`).
- `submit.sh` — обёртка над `sbatch`: подхватывает `config.sh`, проверяет наличие бинарника и отправляет `task.sbatch`.
- `task.sbatch` — основной Slurm-скрипт запуска экспериментов по конфигам из `experiments/*.conf`.
- `README.md` — документация модуля.

### Исходный код (`src/`)
- `gpu_benchmark.c` — точка входа `main()`: до `MPI_Init` выбирает GPU, ближайший IB-адаптер по `/sys` и выставляет переменные UCX; после `MPI_Init` проверяет распределение GPU, печатает шапку и запускает нужный режим.
- `gpu_one_to_one.c`, `gpu_one_to_one.h` — режим `one_to_one`: поочерёдное измерение всех пар GPU (блокирующий и неблокирующий обмен, синхронизация пары `rendezvous`, обход пар разных CPU через общий буфер `--sys-via-host`, случайный порядок, `--prespin-sec`, `--probe`, `--cpu-log`, `--verify`).
- `gpu_simultaneous.c`, `gpu_simultaneous.h` — одновременные режимы (`all_to_all`, `one_to_all`, `all_to_one`): неблокирующие `MPI_Irecv`/`MPI_Isend` + `MPI_Waitany` с общим барьером перед итерацией.
- `gpu_common.c`, `gpu_common.h` — общие утилиты: разбор аргументов, расчёт статистик (`fill_ack`), печать результатов и запись `.raw`/`.sprobe`/`.scpu`, проверка данных (`--verify`), привязка потока (`--pin-main`), генератор случайных чисел и тесты CPU (`core_ns`, `l3_ns`), общее окно в RAM (`MPI_Win_allocate_shared`).

### Сборка (`build/`)
- `build.sh` — компиляция программы `gpu_benchmark` через `srun` на GPU-узле с автоопределением переменной UCX для буферов фрагментов.
- `build_ucx.sh`, `_ucx_build_job.sh` — скачивание и сборка UCX с поддержкой CUDA в `~/opt`.
- `build_openmpi.sh`, `_openmpi_build_job.sh` — сборка Open MPI с поддержкой UCX, CUDA, Slurm/PMIx и правкой публикации адреса UCX.

### Эксперименты (`experiments/`)
- `README.md` — описание форматов и правил составления `.conf`-файлов.
- `submit_series.sh` — отправка серии из `N` независимых заданий одного эксперимента подряд на одни узлы.
- `default.conf` — базовый одиночный запуск.
- `main.conf` — основной эксперимент (полная методика и варианты без отдельных шагов, пороги UCX).
- `reproducibility.conf` — проверка повторяемости (`full` vs `old` на сетке 64 Б – 16 МБ).
- `host_proto.conf` — проверка таблиц протоколов UCX в средах `host` и `custom`.
- `modes_method.conf` — сравнение режимов `one_to_one`, `one_to_all`, `all_to_one`, `all_to_all` по методике (2 GPU на узел).
- `modes_4gpu.conf` — сравнение всех 4 режимов на 2 узлах по 4 GPU (с автоматическим `--sys-via-host` в `custom`).
- `warmup300.conf` — проверка прогрева 300 передач против 100 (устранение медленного начала NVLink).
- `autothresh_method.conf` — замеры `auto` / `eager` / `rndv` для поиска оптимального порога UCX.
- `p2pcheck.conf` — сравнение `MPI_Send` и `MPI_Isend + MPI_Wait`.
- `verify.conf` — проверка корректности передаваемых данных (`--verify`).
- `error_budget.conf` — контрольные эксперименты оценки погрешностей измерения (таймер `MPI_Wtime`, стоимость `cudaDeviceSynchronize` и проверка `--no-cuda-sync --verify`, дрейф часов, джиттер слотов RTT `--rtt-jitter-log`, `--wait some` vs `--wait any`, искусственный сдвиг старта `--rtt-skew-us`, влияние диагностики); обработка — `analysis/error_budget.py`.

### Анализ маршрутов (`paths/`)
- `collect_env.sh` — сбор снимка топологии узла (`nvidia-smi topo`, `ibv_devinfo`, дерево PCIe, `ucx_info`).
- `paths_possible.py` — полный перебор теоретически возможных маршрутов GPU → GPU по графу узла из снимка `collect_env.sh`.

### Обработка результатов (`analysis/`)
- `py.sh`, `requirements.txt` — создание виртуального окружения Python с зависимостями (`numpy`, `matplotlib`, `netCDF4` и др.).
- `results.sh` — пакетная генерация теплокарт, графиков и NetCDF-файлов по каталогу `results/`.
- `gpu_io.py` — парсер файлов результатов (`.txt`, `.raw`, `.sprobe`, `.scpu`).
- `gpu_heatmap.py`, `gpu_plot.py`, `gpu_netcdf.py` — построение матриц-теплокарт, графиков и экспорт в NetCDF.
- `autothresh.py`, `p2pcheck.py` — скрипты анализа оптимального порога rendezvous и сравнения `MPI_Send` vs `MPI_Isend`.
- `series/` (`probe.py`, `summary.py`, `figs.py`) — анализ структуры серий задержек (поиск сдвигов уровня PELT и периодичности Ломба — Скаргла).
