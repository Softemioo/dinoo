import os
import random
import time

import numpy as np
from playwright.sync_api import sync_playwright

GAME_URL = "https://wayou.github.io/t-rex-runner/"
LOOP_DELAY = 0.01
JUMP_COOLDOWN = 0.08
JUMP_LEAD = 13.0
DUCK_LEAD = 15.0
MIN_LEAD = 60.0
MIN_DUCK_LEAD = 80.0

EPISODES = 150          # сколько игр сыграем
ALPHA = 0.1             # как быстро меняем мнение: на 10% за шаг
GAMMA = 0.9             # насколько важно будущее
EPSILON = 0.1           # доля случайных шагов при обучении
STEP_DELAY = 0.05       # пауза между шагами, секунды
MAX_STEPS = 1500        # потолок шагов на одну игру
MODEL_FILE = "q_table.npy"   # файл, где лежит таблица
TRAIN_MODE = False      # учимся или только играем
LOAD_MODEL = True       # загружать таблицу при старте
SAVE_MODEL = True       # сохранять таблицу в файл

q_table = {
    0: [-18.4, -31.2],     # далеко:  distance > 150
    1: [-29.7, -14.8],     # средне:  70 < distance <= 150
    2: [-51.29, -22.30],   # близко:  distance <= 70  -> argmax = 1 -> прыжок
}


def discretize_state(distance):
    """Сводит расстояние к 0/1/2 (слайд 23)."""
    if distance > 150:
        return 0
    elif distance > 70:
        return 1
    else:
        return 2


def load_q_table():
    """Загружает таблицу из MODEL_FILE, если LOAD_MODEL и файл есть (слайд 21)."""
    global q_table
    if LOAD_MODEL and os.path.exists(MODEL_FILE):
        q_table = np.load(MODEL_FILE, allow_pickle=True).item()
        print("Загружена сохранённая Q-таблица.")
    else:
        print("Q-таблица создана с нуля.")


def save_q_table():
    """Сохраняет таблицу в MODEL_FILE, если SAVE_MODEL (слайд 21)."""
    if SAVE_MODEL:
        np.save(MODEL_FILE, q_table)
        print(f"Q-таблица сохранена в файл {MODEL_FILE}")


def choose_action(state):
    """ε-greedy: при обучении 10% случайный ход, иначе argmax (слайд 24)."""
    if TRAIN_MODE and random.random() < EPSILON:
        return random.choice([0, 1])
    return int(np.argmax(q_table[state]))


def update_q_table(state, action, reward, next_state):
    """Формула Беллмана: старое мнение + доля ошибки (слайд 25)."""
    current_q = q_table[state][action]
    if next_state == -1:
        max_next_q = 0
    else:
        max_next_q = max(q_table[next_state])
    new_q = current_q + ALPHA * (reward + GAMMA * max_next_q - current_q)
    q_table[state][action] = new_q


def get_state(page):
    try:
        return page.evaluate(
            """
            () => {
                const runner = window.Runner?.instance_;
                if (!runner) {
                    return { status: "NO_RUNNER" };
                }
                if (runner.crashed) {
                    return { status: "DEAD" };
                }
                if (!runner.playing) {
                    return { status: "NOT_PLAYING" };
                }
                const dinoX = runner.tRex.xPos;
                const obstacles = runner.horizon?.obstacles || [];
                let target = null;
                let bestDistance = Infinity;
                for (const obstacle of obstacles) {
                    const distance = obstacle.xPos - dinoX;
                    if (distance >= -obstacle.width && distance < bestDistance) {
                        bestDistance = distance;
                        target = obstacle;
                    }
                }
                if (!target) {
                    return {
                        status: "OK",
                        type: "NONE",
                        distance: 9999,
                        speed: runner.currentSpeed || 6,
                        yPos: 0
                    };
                }
                return {
                    status: "OK",
                    type: target.typeConfig?.type || "CACTUS",
                    distance: bestDistance,
                    speed: runner.currentSpeed || 6,
                    yPos: target.yPos || 0
                };
            }
            """
        )
    except Exception:
        return {"status": "ERROR"}

def start_game(page):
    page.locator("canvas").click()
    time.sleep(0.3)
    page.keyboard.press("Space")
    time.sleep(1.0)

def main():
    print("Запускаем программу...")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome",
            headless=False,
            args=["--disable-gpu", "--disable-extensions"]
        )
        page = browser.new_page(viewport={"width": 800, "height": 600})
        print("Открываем игру...")
        page.goto(GAME_URL, wait_until="networkidle")
        print("Ждём загрузку игры...")
        time.sleep(2.5)

        start_game(page)
        print("Динозавр побежал. Бесконечный цикл запущен.")

        errors = 0
        cooldown = 0.0
        ducking = False
        while True:
            state = get_state(page)
            status = state.get("status")

            if status == "OK":
                errors = 0
                cooldown = max(0.0, cooldown - LOOP_DELAY)
                obstacle_type = state.get("type", "NONE")
                distance = state.get("distance", 9999)
                speed = state.get("speed", 6)
                y_pos = state.get("yPos", 0)

                duck_bird = (
                    obstacle_type == "PTERODACTYL"
                    and 55 < y_pos < 90
                    and distance < max(MIN_DUCK_LEAD, speed * DUCK_LEAD)
                )

                if duck_bird and not ducking:
                    page.keyboard.down("ArrowDown")
                    ducking = True
                elif not duck_bird and ducking:
                    page.keyboard.up("ArrowDown")
                    ducking = False

                if not ducking and cooldown <= 0:
                    need_jump = obstacle_type != "PTERODACTYL" or y_pos >= 90
                    threshold = max(MIN_LEAD, speed * JUMP_LEAD)
                    if need_jump and distance < threshold:
                        page.keyboard.press("Space")
                        cooldown = JUMP_COOLDOWN

            elif status == "DEAD":
                errors = 0
                if ducking:
                    page.keyboard.up("ArrowDown")
                    ducking = False
                time.sleep(1.0)
                page.keyboard.press("Space")
                time.sleep(1.0)
                cooldown = 0.0

            else:
                errors += 1
                if errors > 30:
                    print("Что-то пошло не так, перезагружаем страницу...")
                    if ducking:
                        page.keyboard.up("ArrowDown")
                        ducking = False
                    page.reload(wait_until="networkidle")
                    time.sleep(2.5)
                    start_game(page)
                    errors = 0
                    cooldown = 0.0
                else:
                    time.sleep(0.2)

            time.sleep(LOOP_DELAY)

if __name__ == "__main__":
    main()