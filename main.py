import random
import tkinter as tk
from tkinter import messagebox


class SnakeGame:
    CELL_SIZE = 24
    COLUMNS = 25
    ROWS = 20
    SPEED_MS = 110

    BG_COLOR = "#111827"
    GRID_COLOR = "#1f2937"
    SNAKE_HEAD_COLOR = "#22c55e"
    SNAKE_BODY_COLOR = "#16a34a"
    FOOD_COLOR = "#ef4444"
    TEXT_COLOR = "#f9fafb"

    def __init__(self, root):
        self.root = root
        self.root.title("Snake Game")
        self.root.resizable(False, False)
        self.root.configure(bg=self.BG_COLOR)

        self.score_var = tk.StringVar()
        header = tk.Frame(root, bg=self.BG_COLOR)
        header.pack(fill=tk.X, padx=12, pady=(10, 6))

        tk.Label(
            header,
            text="Snake",
            font=("Segoe UI", 18, "bold"),
            fg=self.TEXT_COLOR,
            bg=self.BG_COLOR,
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            textvariable=self.score_var,
            font=("Segoe UI", 12),
            fg=self.TEXT_COLOR,
            bg=self.BG_COLOR,
        ).pack(side=tk.RIGHT)

        width = self.COLUMNS * self.CELL_SIZE
        height = self.ROWS * self.CELL_SIZE
        self.canvas = tk.Canvas(
            root,
            width=width,
            height=height,
            bg=self.BG_COLOR,
            highlightthickness=1,
            highlightbackground="#374151",
        )
        self.canvas.pack(padx=12, pady=(0, 10))

        controls = tk.Frame(root, bg=self.BG_COLOR)
        controls.pack(fill=tk.X, padx=12, pady=(0, 10))
        tk.Button(
            controls,
            text="Restart",
            command=self.start_game,
            font=("Segoe UI", 10),
            cursor="hand2",
        ).pack(side=tk.LEFT)
        self.pause_button = tk.Button(
            controls,
            text="Pause",
            command=self.toggle_pause,
            font=("Segoe UI", 10),
            cursor="hand2",
        )
        self.pause_button.pack(side=tk.LEFT, padx=(8, 0))
        tk.Label(
            controls,
            text="Arrow keys: move    Space: pause",
            fg="#9ca3af",
            bg=self.BG_COLOR,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        root.bind("<KeyPress>", self.handle_key)
        self.start_game()

    def start_game(self):
        self.snake = [
            (self.COLUMNS // 2, self.ROWS // 2),
            (self.COLUMNS // 2 - 1, self.ROWS // 2),
            (self.COLUMNS // 2 - 2, self.ROWS // 2),
        ]
        self.direction = (1, 0)
        self.next_direction = self.direction
        self.score = 0
        self.paused = False
        self.game_over = False
        self.pause_button.config(text="Pause")
        self.place_food()
        self.draw()
        self.schedule_next_move()

    def place_food(self):
        available = [
            (x, y)
            for x in range(self.COLUMNS)
            for y in range(self.ROWS)
            if (x, y) not in self.snake
        ]
        self.food = random.choice(available) if available else None

    def handle_key(self, event):
        key = event.keysym.lower()
        directions = {
            "up": (0, -1),
            "down": (0, 1),
            "left": (-1, 0),
            "right": (1, 0),
        }

        if key in directions:
            candidate = directions[key]
            if candidate != (-self.direction[0], -self.direction[1]):
                self.next_direction = candidate
        elif key == "space":
            self.toggle_pause()

    def toggle_pause(self):
        if self.game_over:
            return
        self.paused = not self.paused
        self.pause_button.config(text="Resume" if self.paused else "Pause")
        self.draw()
        if not self.paused:
            self.schedule_next_move()

    def schedule_next_move(self):
        if not self.paused and not self.game_over:
            self.root.after(self.SPEED_MS, self.move)

    def move(self):
        if self.paused or self.game_over:
            return

        self.direction = self.next_direction
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        new_head = (head_x + dx, head_y + dy)

        hit_wall = not (
            0 <= new_head[0] < self.COLUMNS
            and 0 <= new_head[1] < self.ROWS
        )
        hit_body = new_head in self.snake[:-1]
        if hit_wall or hit_body:
            self.finish_game()
            return

        self.snake.insert(0, new_head)
        if new_head == self.food:
            self.score += 1
            self.place_food()
        else:
            self.snake.pop()

        self.draw()
        self.schedule_next_move()

    def finish_game(self):
        self.game_over = True
        self.draw()
        self.root.after(
            50,
            lambda: messagebox.askyesno(
                "Game Over",
                f"Your score: {self.score}\nPlay again?",
                parent=self.root,
            )
            and self.start_game(),
        )

    def draw(self):
        self.canvas.delete("all")
        self.score_var.set(f"Score: {self.score}")

        for x in range(self.COLUMNS + 1):
            px = x * self.CELL_SIZE
            self.canvas.create_line(
                px,
                0,
                px,
                self.ROWS * self.CELL_SIZE,
                fill=self.GRID_COLOR,
            )
        for y in range(self.ROWS + 1):
            py = y * self.CELL_SIZE
            self.canvas.create_line(
                0,
                py,
                self.COLUMNS * self.CELL_SIZE,
                py,
                fill=self.GRID_COLOR,
            )

        if self.food is not None:
            self.draw_cell(self.food, self.FOOD_COLOR, inset=4)

        for index, segment in enumerate(self.snake):
            color = self.SNAKE_HEAD_COLOR if index == 0 else self.SNAKE_BODY_COLOR
            self.draw_cell(segment, color, inset=2)

        if self.paused and not self.game_over:
            self.canvas.create_text(
                self.COLUMNS * self.CELL_SIZE / 2,
                self.ROWS * self.CELL_SIZE / 2,
                text="PAUSED",
                fill=self.TEXT_COLOR,
                font=("Segoe UI", 24, "bold"),
            )

    def draw_cell(self, position, color, inset):
        x, y = position
        left = x * self.CELL_SIZE + inset
        top = y * self.CELL_SIZE + inset
        right = (x + 1) * self.CELL_SIZE - inset
        bottom = (y + 1) * self.CELL_SIZE - inset
        self.canvas.create_rectangle(
            left,
            top,
            right,
            bottom,
            fill=color,
            outline="",
        )


if __name__ == "__main__":
    root = tk.Tk()
    SnakeGame(root)
    root.mainloop()

