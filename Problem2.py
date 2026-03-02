import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


def equations(vars, x1, y1, R, a, c):
    """
    Defines the system of equations for the intersection.
    eq1: (y - y1)^2 + (x - x1)^2 - R^2 = 0 (Circle)
    eq2: y - (a * x^2 + c) = 0 (Parabola)
    """
    x, y = vars
    eq1 = (y - y1) ** 2 + (x - x1) ** 2 - R ** 2
    eq2 = y - (a * x ** 2 + c)
    return [eq1, eq2]


def main():
    # Parameters from HW assignment [cite: 19, 21]
    x1, y1 = 1.0, 0.0  # Center of circle
    R = 4.0  # Radius (sqrt of 16)
    a = 0.5  # Parabola width
    c = 1.0  # Parabola offset

    # We use different starting guesses to find different intersection points
    points = []
    guesses = [(-2, 2), (2, 2)]

    print("--- Problem 2: Circle and Parabola Intersection ---")
    for g in guesses:
        # Using fsolve as requested [cite: 17]
        sol = fsolve(equations, g, args=(x1, y1, R, a, c))
        points.append(sol)
        print(f"Intersection found at: x = {sol[0]:.3f}, y = {sol[1]:.3f}")

    # Plotting from -10 to 10 on both axes [cite: 20]
    x_vals = np.linspace(-10, 10, 500)

    # Parabola y values
    y_para = a * x_vals ** 2 + c

    # Circle y values (calculated in two halves)
    # Using np.maximum to avoid square roots of negative numbers
    y_circ_top = y1 + np.sqrt(np.maximum(0, R ** 2 - (x_vals - x1) ** 2))
    y_circ_bottom = y1 - np.sqrt(np.maximum(0, R ** 2 - (x_vals - x1) ** 2))

    plt.figure(figsize=(8, 8))
    plt.plot(x_vals, y_para, label="Parabola: y=0.5x^2+1", color='blue')

    # Plotting the circle halves
    plt.plot(x_vals, y_circ_top, color='red', label="Circle: (y-y1)^2+(x-x1)^2=16")
    plt.plot(x_vals, y_circ_bottom, color='red')

    # Mark the intersection points
    for i, p in enumerate(points):
        plt.plot(p[0], p[1], 'go', markersize=8)
        plt.annotate(f"({p[0]:.2f}, {p[1]:.2f})", (p[0], p[1]), textcoords="offset points", xytext=(0, 10), ha='center')

    plt.xlim(-10, 10)
    plt.ylim(-10, 10)
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.title("Meeting Point of Circle and Parabola")
    plt.show()


if __name__ == "__main__":
    main()