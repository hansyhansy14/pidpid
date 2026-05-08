import numpy as np
import control as ctrl
import matplotlib.pyplot as plt

# system
num = [0.44] # factor at the beginning of equation >>0.5<</(4*s^2+2*s+1)
den = [4, 2, 1] # 0.5/(4*s^2+2*s+1) 4; 2; 1; in that order, so 4*s^2 + 2*s + 1
sys = ctrl.TransferFunction(num, den)

# pid
Kp = 11.0
Ki = 4.1666667
Kd = 10.0

C = ctrl.TransferFunction([Kd, Kp, Ki], [1, 0])

# closed-loop system
T = ctrl.feedback(C * sys, 1)

# time
t = np.arange(0, 10, 0.01)

# step response without pid
t_out, y = ctrl.step_response(sys, t)

# tangent at t0
t0 = 2
y0 = np.interp(t0, t_out, y)

print(f"Wert der Tangente an t0 = {t0:.2f} s ist y0 = {y0:.4f}")

# slope of tangent
dy = np.gradient(y, t_out)
m = np.interp(t0, t_out, dy)

# tangent line
t_tangent = t0 + np.arange(-2, 4, 0.01)
y_tangent = m * (t_tangent - t0) + y0

# plot config
plt.figure()
t_cl, y_cl = ctrl.step_response(T, t)

plt.plot(t_cl, y_cl, label="mit PID")
plt.plot(t_out, y, label="ohne PID")

plt.plot(t_tangent, y_tangent, "r--")

plt.grid()
plt.legend()
plt.title("Sprungantwort des Systems mit und ohne PID-Regler")
plt.xlabel("Zeit (s)")
plt.ylabel("Ausgang")

plt.show()