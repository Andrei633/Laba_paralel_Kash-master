import os, sys, time, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count, freeze_support, shared_memory, util
from PIL import Image, ImageOps

# ---------------- ПАРАМЕТРЫ ----------------
IMAGE_PATH = "target_map.jpg"
SIZE = 512
TOTAL_AGENTS = 500
ITERATIONS = 100000
PROCESS_COUNTS = [12]
CONTRAST = True
SMOOTH_SIGMA = 0.0
PREVIEW_ONLY = False
RESULTS_DIR = "results"
SEED = 42

DIRS = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
G = {}


def load_target_map(path, size):
    if os.path.exists(path):
        img = ImageOps.exif_transpose(Image.open(path)).convert("L")
        if CONTRAST:
            img = ImageOps.autocontrast(img, cutoff=1)
        img = img.resize((size, size), Image.LANCZOS)
        bright = np.array(img, dtype=float)
    else:
        print(f"Файл {path} не найден, использую тестовую карту.")
        y, x = np.mgrid[0:size, 0:size]
        bright = 255 * (1 - np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 5) ** 2)))
    weight = (255.0 - bright) / 255.0
    return weight * 255.0 + 1e-3


def init_worker(names, H, W, N):
    shms = [shared_memory.SharedMemory(name=nm) for nm in names]
    views = [shms[0].buf.cast("i"), shms[1].buf.cast("d"),
             shms[2].buf.cast("i"), shms[3].buf.cast("i"),
             shms[4].buf.cast("d")]
    G["n"], G["Pn"], G["ax"], G["ay"], G["visits"] = views
    G["H"], G["W"], G["N"] = H, W, N

    def cleanup():
        for v in views:
            v.release()
        for s in shms:
            s.close()
    util.Finalize(None, cleanup, exitpriority=10)


def step(args):
    """Агент выбирает следующую ячейку пропорционально целевому весу соседей,
    оставляет след в каждой посещённой ячейке."""
    start, end, seed = args
    n, Pn, ax, ay, visits = G["n"], G["Pn"], G["ax"], G["ay"], G["visits"]
    H, W, N = G["H"], G["W"], G["N"]
    order = list(range(start, end))
    random.Random(seed).shuffle(order)
    for k in order:
        x, y = ax[k], ay[k]
        c = y * W + x
        # собираем соседей и их веса
        neighbors = []
        weights = []
        for dx, dy in DIRS:
            xx, yy = x + dx, y + dy
            if 0 <= xx < W and 0 <= yy < H:
                q = yy * W + xx
                neighbors.append((xx, yy))
                weights.append(Pn[q])
        # добавляем текущую ячейку с её весом (чтобы агент мог остаться)
        neighbors.append((x, y))
        weights.append(Pn[c])
        total = sum(weights)
        if total > 0:
            r = random.random() * total
            acc = 0
            bx, by = x, y
            for (xx, yy), w in zip(neighbors, weights):
                acc += w
                if r <= acc:
                    bx, by = xx, yy
                    break
        else:
            bx, by = x, y
        # обновляем счётчики n (для дефицита, если нужен) и visits
        if (bx, by) != (x, y):
            n[c] -= 1
            n[by * W + bx] += 1
        ax[k], ay[k] = bx, by
        visits[by * W + bx] += 1

def similarity(P, n, block=4):
    H, W = P.shape
    h, w = H // block * block, W // block * block
    a = P[:h, :w].reshape(h // block, block, w // block, block).mean((1, 3))
    b = n[:h, :w].reshape(h // block, block, w // block, block).mean((1, 3))
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def density(x, y, H, W):
    return np.bincount(y * W + x, minlength=H * W).reshape(H, W)


def run(P, N, iters, nproc, seed=SEED):
    H, W = P.shape
    Pn = (P / P.sum()).ravel()
    rng = np.random.default_rng(seed)
    x0 = rng.integers(0, W, N).astype(np.int32)
    y0 = rng.integers(0, H, N).astype(np.int32)

    sizes = [H * W * 4, H * W * 8, N * 4, N * 4, H * W * 8]
    shms = [shared_memory.SharedMemory(create=True, size=s) for s in sizes]
    n = np.ndarray(H * W, np.int32, shms[0].buf)
    Pv = np.ndarray(H * W, np.float64, shms[1].buf)
    ax = np.ndarray(N, np.int32, shms[2].buf)
    ay = np.ndarray(N, np.int32, shms[3].buf)
    visits = np.ndarray(H * W, np.float64, shms[4].buf)
    Pv[:] = Pn; ax[:] = x0; ay[:] = y0; visits[:] = 0
    n[:] = np.bincount(ay * W + ax, minlength=H * W)

    pool = Pool(nproc, initializer=init_worker,
                initargs=([s.name for s in shms], H, W, N))
    bounds = np.linspace(0, N, nproc + 1).astype(int)
    errs, sims = [], []
    t0 = time.perf_counter()
    for it in range(iters):
        jobs = [(bounds[j], bounds[j + 1], seed * 10**6 + it * 100 + j) for j in range(nproc)]
        pool.map(step, jobs, chunksize=1)
        n[:] = np.bincount(ay * W + ax, minlength=H * W)
        errs.append(np.abs(Pn - n / N).sum())
        sims.append(similarity(Pn.reshape(H, W), n.reshape(H, W).astype(float)))
        if (it + 1) % 1000 == 0 or it == iters - 1:
            print(f"  [{nproc} проц.] итерация {it + 1}/{iters}  сходство={sims[-1]:.3f}  "
                  f"прошло {time.perf_counter() - t0:.0f} с", flush=True)
    t = time.perf_counter() - t0

    fx, fy = ax.copy(), ay.copy()
    fv = visits.copy()
    del n, Pv, ax, ay, visits
    pool.close(); pool.join()
    for s in shms:
        try:
            s.close()
        except BufferError:
            pass
        try:
            s.unlink()
        except FileNotFoundError:
            pass
    return {"processes": nproc, "time": t, "errs": errs, "sims": sims,
            "x": fx, "y": fy, "x0": x0, "y0": y0, "visits": fv}


def save_results(results, P):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    H, W = P.shape
    procs = [r["processes"] for r in results]
    times = [r["time"] for r in results]
    base = times[0]
    last = results[-1]

    d = last["visits"].reshape(H, W)
    vmax = d.max()

    fig, a = plt.subplots(1, 3, figsize=(18, 6))
    a[0].imshow(P, cmap="gray_r", interpolation="bicubic"); a[0].set_title("Целевая карта")
    a[1].imshow(density(last["x0"], last["y0"], H, W), cmap="gray_r"); a[1].set_title("Начальное положение агентов")
    a[2].imshow(d, cmap="gray_r", interpolation="nearest", vmin=0, vmax=vmax)
    a[2].set_title(f"Следы: {TOTAL_AGENTS} агентов, {ITERATIONS} итераций")
    for ax_ in a:
        ax_.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "image_vs_agents.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 10))
    plt.imshow(d, cmap="gray_r", interpolation="nearest", vmin=0, vmax=vmax)
    plt.axis("off")
    plt.savefig(os.path.join(RESULTS_DIR, "silhouette.png"), dpi=300, bbox_inches="tight")
    plt.close()

    rng = np.random.default_rng(0)
    jx = last["x"] + rng.random(len(last["x"]))
    jy = last["y"] + rng.random(len(last["y"]))
    plt.figure(figsize=(10, 10))
    plt.scatter(jx, jy, s=0.6, c="black", linewidths=0)
    plt.xlim(0, W); plt.ylim(H, 0); plt.gca().set_aspect("equal"); plt.axis("off")
    plt.savefig(os.path.join(RESULTS_DIR, "agents_final_points.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.scatter(last["x0"], last["y0"], s=0.3, c="red", linewidths=0)
    plt.xlim(0, W); plt.ylim(H, 0); plt.gca().set_aspect("equal")
    plt.title("Начальное положение агентов")
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "agents_initial.png"), dpi=200)
    plt.close()

    fig, a = plt.subplots(1, 2, figsize=(13, 5))
    a[0].plot(last["errs"]); a[0].set_title("Ошибка по итерациям")
    a[0].set_xlabel("Итерация"); a[0].set_ylabel("sum|P/sumP - n/N|"); a[0].grid(True, alpha=0.3)
    a[1].plot(last["sims"]); a[1].set_title("Сходство с оригиналом (блоки 4x4)")
    a[1].set_xlabel("Итерация"); a[1].set_ylabel("Корреляция"); a[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "convergence.png"), dpi=200)
    plt.close()

    if len(procs) > 1:
        plt.figure(figsize=(8, 5))
        plt.plot(procs, times, "o-", lw=2)
        for p, t in zip(procs, times):
            plt.annotate(f"{t:.1f}", (p, t), textcoords="offset points", xytext=(0, 8), ha="center")
        plt.xticks(procs); plt.grid(True, alpha=0.3)
        plt.title("Зависимость времени выполнения от числа процессов")
        plt.xlabel("Число процессов"); plt.ylabel("Время, с")
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "time_vs_processes.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.plot(procs, [base / t for t in times], "o-", label="ускорение")
        plt.plot(procs, procs, "--", label="идеальное")
        plt.xticks(procs); plt.grid(True, alpha=0.3); plt.legend()
        plt.title("Ускорение"); plt.xlabel("Число процессов"); plt.ylabel("S = T1 / Tp")
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "speedup.png"), dpi=200)
        plt.close()

    with open(os.path.join(RESULTS_DIR, "results.txt"), "w", encoding="utf-8") as f:
        f.write("Результаты эксперимента QCM (режим следов)\n")
        f.write(f"Агентов: {TOTAL_AGENTS}, карта: {SIZE}x{SIZE}, итераций: {ITERATIONS}\n")
        f.write(f"Изображение: {IMAGE_PATH}\n\n")
        for r in results:
            f.write(f"Процессов: {r['processes']:2d} | Время: {r['time']:.3f} с | "
                    f"Ускорение: {base / r['time']:.2f} | Ошибка: {r['errs'][-1]:.4f} | "
                    f"Сходство: {r['sims'][-1]:.3f}\n")


def main():
    global IMAGE_PATH
    if len(sys.argv) > 1:
        IMAGE_PATH = sys.argv[1]
    P = load_target_map(IMAGE_PATH, SIZE)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(P, cmap="gray_r", interpolation="bicubic")
    plt.axis("off"); plt.title("Целевая карта: сколько следов должно быть в каждой ячейке")
    plt.savefig(os.path.join(RESULTS_DIR, "target_preview.png"), dpi=150, bbox_inches="tight")
    plt.close()
    if PREVIEW_ONLY:
        print("Сохранён results/target_preview.png")
        return

    print("Логических процессоров:", cpu_count())
    print(f"Следов на ячейку в среднем: {TOTAL_AGENTS * ITERATIONS / (SIZE * SIZE):.0f}")
    results = []
    for p in PROCESS_COUNTS:
        r = run(P, TOTAL_AGENTS, ITERATIONS, p)
        results.append(r)
        print(f"Процессов: {p:2d} | Время: {r['time']:.2f} с | "
              f"Ускорение: {results[0]['time'] / r['time']:.2f} | "
              f"Ошибка: {r['errs'][-1]:.4f} | Сходство: {r['sims'][-1]:.3f}", flush=True)

    save_results(results, P)
    print("Готово. Результаты в папке:", RESULTS_DIR)


if __name__ == "__main__":
    freeze_support()
    main()