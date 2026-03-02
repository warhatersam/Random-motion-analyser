import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import figure
from scipy.optimize import curve_fit


def calculateSubtractionError(dx, dy):
    """ Propagate the error of x - y, where <dx> is the error on x
    and <dy> is the error on y"""

    return np.sqrt(np.square(dx) + np.square(dy))


def calculateAverageError(x_s: list, dx_s: list) -> float:
    error_squared = 0
    for i in range(len(x_s)):
        error_squared += ((1 / len(x_s)) * dx_s[i]) ** 2

    return error_squared ** (1 / 2)


def BrownianModel(r, k):
    diameter = 1.9 * (10 ** -6)
    visco = 1 * (1 - (.02 * (20 - 23.35)))
    T = 296.5
    t = 0.5
    gamma = 6 * np.pi * visco * diameter / 2
    D = k * T / gamma
    result = (r / (2 * D * t)) * np.exp(-(r ** 2) / (4 * D * t))
    return result


def linearModel(t, k):
    return t * k


def slopeToK(m):
    diameter = 1.9 * (10 ** -6)
    visco = (1 * (1 - (.02 * (23.35 - 20)))) * 10
    T = 296.5
    gamma = 6 * np.pi * visco * diameter / 2
    k = m * gamma / (6 * T)
    return k


def slopeToKUnc(m, dm):
    diameter = 1.9 * (10 ** -6)
    dD = 0.1 * (10 ** -6)

    T = 296.5
    dT = 0.5

    visco = 1/1000
    dV = 0.05/1000

    k = 3 * np.pi * diameter * visco * (1 - (.02 * (T - 273.15 - 20))) * m / (
            2 * T)

    dk_dm = (3 * visco * np.pi * (1 * (1 - (.02 * (T - 273.15 - 20))))
             * diameter / (2 * T))

    dk_dD = (3 * m * np.pi * visco * (1 - (.02 * (T - 273.15 - 20))) / (2 * T))

    dk_dV = (3 * m * np.pi * (1 - (.02 * (T - 273.15 - 20))) * diameter / (
            2 * T))

    dk_dT = -1 * (3 * m * np.pi * visco * diameter * 3.4315) / (T ** 2)

    k_unc_squared = ((dk_dm * dm) ** 2 + (dk_dD * dD) ** 2 + (dk_dV * dV) ** 2
                     + (dk_dT * dT) ** 2)

    return k, np.sqrt(k_unc_squared)


def linearModelUncertainty(x, m, c, dx, dm, dc):
    return np.sqrt(np.square(np.multiply(m, dx)) + np.square(np.multiply(x, dm))
                   + np.square(dc))


def calculateResidual(y, y_predict):
    """Calculate the residual between predicted and actual y values"""
    return y - y_predict


def reduced_chi(y, y_est, err, ddof):
    """Calculate the reduced chi square value of prediction"""
    residual = calculateResidual(y, y_est)
    return np.sum(np.square(residual / err)) / (len(residual) - ddof)


def residual_uncertainties(yerr, predicted_err):
    """Calculate the error of the residual between yerr and predicted_err"""
    return np.sqrt(np.square(yerr) + np.square(predicted_err))


def calculateRSquared(y_act, y_predicted):
    yMean = np.sum(y_act) / len(y_act)

    SST = np.sum(np.square(y_act - yMean))
    SSR = np.sum(np.square(y_predicted - yMean))
    return SSR / SST


def calculateDeviation(actual_value, theoretical_value):
    """
    Calculate the deviation between an actual value and the theoretical value.
    """
    return np.abs(actual_value - theoretical_value) / actual_value


def calculateDeviationError(actual_value, theoretical_value, da, dt):
    """
    Calculate the uncertainty deviation between an actual value and
    the theoretical value where <da> is the error on <actual_value> and
    <dt> is the error on <theoretical_value>.
    """

    partial_a = (theoretical_value * (actual_value - theoretical_value) /
                 ((actual_value ** 2) * np.abs(
                     actual_value - theoretical_value)))

    partial_t = ((theoretical_value - actual_value) /
                 (actual_value * np.abs(actual_value - theoretical_value)))

    return np.sqrt(np.square(partial_a * da) + np.square(partial_t * dt))



data_files = os.listdir("Data")
SECONDS_PER_FRAME = 1
DISTANCE_OF_PIXEL = 0.12048 * (10 ** -6)
DISTANCE_OF_PIXEL_UNC = 0.003 * (10 ** -6)
MAX_LINES = 119

all_x_displacement = [[]]
all_y_displacement = [[]]

all_x_displacement_unc = [[]]
all_y_displacement_unc = [[]]

# all_x_displacement_squared = [[]]
# all_y_displacement_squared = [[]]
#
# all_x_displacement_squared_unc = [[]]
# all_y_displacement_squared_unc = [[]]
for data_file in data_files:
    f = open("Data/" + data_file, 'r')
    f.readline()
    f.readline()
    first_data_point = f.readline().split("	")
    x_0 = float(first_data_point[0])
    y_0 = float(first_data_point[1])
    time_steps = 0
    for line in f:
        if time_steps < MAX_LINES:
            line = line.split("	")
            x_bead = float(line[0])
            y_bead = float(line[1])
            if time_steps >= len(all_x_displacement):
                all_x_displacement.append([])
                all_y_displacement.append([])
                all_x_displacement_unc.append([])
                all_y_displacement_unc.append([])

            all_x_displacement[time_steps].append(
                (x_bead - x_0) * DISTANCE_OF_PIXEL)
            all_y_displacement[time_steps].append(
                (y_bead - y_0) * DISTANCE_OF_PIXEL)

            all_x_displacement_unc[time_steps].append(
                (x_bead - x_0) * DISTANCE_OF_PIXEL_UNC)
            all_y_displacement_unc[time_steps].append(
                (y_bead - y_0) * DISTANCE_OF_PIXEL_UNC)
            time_steps += 1
    f.close()

all_x_displacement = np.array(all_x_displacement)
all_y_displacement = np.array(all_y_displacement)

all_x_displacement_unc = np.array(all_x_displacement_unc)
all_y_displacement_unc = np.array(all_y_displacement_unc)

dt = np.linspace(0, len(all_x_displacement) - 1, len(all_x_displacement))

figure(1)
plt.title("X-Displacement")
figure(2)
plt.title("X-Displacement ^ 2")


all_x_displacement_average = []
all_y_displacement_average = []
all_x_displacement_average_unc = []
all_y_displacement_average_unc = []

all_x_displacement_square_average = []
all_y_displacement_square_average = []
all_x_displacement_square_average_unc = []
all_y_displacement_square_average_unc = []
for n in range(len(all_x_displacement)):
    all_x_displacement_average.append(
        sum(all_x_displacement[n]) / len(all_x_displacement[n]))
    all_y_displacement_average.append(
        sum(all_y_displacement[n]) / len(all_y_displacement[n]))
    all_x_displacement_average_unc.append(calculateAverageError(
        all_x_displacement[n], all_x_displacement_unc[n]))
    all_y_displacement_average_unc.append(calculateAverageError(
        all_y_displacement[n], all_y_displacement_unc[n]))

    all_x_displacement_square_average.append(
        sum(np.square(np.array(all_x_displacement[n]))) / len(
            all_x_displacement[n]))
    all_y_displacement_square_average.append(
        sum(np.square(np.array(all_y_displacement[n]))) / len(
            all_y_displacement[n]))
    all_x_displacement_square_average_unc.append(calculateAverageError(
        np.square(all_x_displacement[n]),
        2 * all_x_displacement[n] * all_x_displacement_unc[n]))
    all_y_displacement_square_average_unc.append(calculateAverageError(
        np.square(all_y_displacement[n]),
        2 * all_y_displacement[n] * all_y_displacement_unc[n]))

all_x_displacement_square_average = np.array(all_x_displacement_square_average)
all_y_displacement_square_average = np.array(all_y_displacement_square_average)

for i in range(len(data_files)):
    x_plot = []
    for j in range(len(all_x_displacement)):
        x_plot.append(all_x_displacement[j][i])

    x_plot = np.array(x_plot)
    plt.figure(1)
    plt.plot(dt, x_plot, label="Data Of " + data_files[i])
    plt.figure(2)
    plt.plot(dt, np.square(x_plot), label="Data Of " + data_files[i])
#
# plt.figure(1)
# plt.legend()
# plt.figure(2)
# plt.legend()
# plt.figure(3)
# plt.title("X-Displacement Average")
# plt.plot(dt, all_x_displacement_average)
#
plt.figure(5)
plt.title("y-Displacement")
plt.figure(6)
plt.title("y-Displacement ^ 2")

for i in range(len(data_files)):
    y_plot = []
    for j in range(len(all_x_displacement)):
        y_plot.append(all_y_displacement[j][i])

    y_plot = np.array(y_plot)
    plt.figure(5)
    plt.plot(dt, y_plot, label="Data Of " + data_files[i])
    plt.legend()
    plt.figure(6)
    plt.plot(dt, np.square(y_plot), label="Data Of " + data_files[i])
plt.figure(5)
plt.legend()

plt.figure(6)
plt.legend()

#
# plt.figure(7)
# plt.title("Y-Displacement Averages")
# plt.plot(dt, all_y_displacement_average)


k = 1.38 * (10 ** -23)
r_squared = (all_x_displacement ** 2) + (all_y_displacement ** 2)
r_squared_unc = np.sqrt(
    ((all_x_displacement * all_x_displacement_unc * 2) ** 2) +
    (all_y_displacement * all_y_displacement_unc * 2) ** 2)

r_squared_average = []
r_squared_average_unc = []
for t in range(len(r_squared)):
    r_squared_average.append(sum(r_squared[t]) / len(r_squared[t]))
    r_squared_average_unc.append(np.sqrt(np.sum(np.square(
        r_squared_unc[t] / len(r_squared[t])))))


x_SMA_opt, x_SMA_cov = curve_fit(linearModel, SECONDS_PER_FRAME * dt,
                                 all_x_displacement_square_average,
                                 sigma=all_x_displacement_square_average_unc,
                                 absolute_sigma=True)
y_SMA_opt, y_SMA_cov = curve_fit(linearModel, SECONDS_PER_FRAME * dt,
                                 all_y_displacement_square_average,
                                 sigma=all_y_displacement_square_average_unc,
                                 absolute_sigma=True)

r_SMA_opt, r_SMA_cov = curve_fit(linearModel, SECONDS_PER_FRAME * dt,
                                 r_squared_average,
                                 sigma=r_squared_average_unc,
                                 absolute_sigma=True)

plt.figure(9)
plt.title("X - Squared Displacement Line")

x_squared_average_model = linearModel(SECONDS_PER_FRAME * dt, x_SMA_opt[0])
x_squared_average_model_unc = linearModelUncertainty(SECONDS_PER_FRAME * dt,
                                                     x_SMA_opt[0], 0, 0,
                                                     np.sqrt(
                                                         np.diagonal(
                                                             x_SMA_cov))[0], 0)

plt.errorbar(SECONDS_PER_FRAME * dt, x_squared_average_model,
             yerr=x_squared_average_model_unc,
             label="Model")
plt.errorbar(SECONDS_PER_FRAME * dt, all_x_displacement_square_average,
             yerr=all_x_displacement_square_average_unc, label="DATA")
plt.legend()
# print(x_SMA_opt[0])
# print(x_SMA_cov[0])
k_x = slopeToKUnc(x_SMA_opt[0], np.sqrt(np.diagonal(x_SMA_cov))[0])
# print(k_x[0], " ± ", k_x[1])
#
# print(calculateRSquared(all_x_displacement_square_average,
#                         x_squared_average_model))

plt.figure(10)
plt.title("Y - Squared Displacement Line")
y_squared_average_model = linearModel(SECONDS_PER_FRAME * dt, y_SMA_opt[0])
y_squared_average_model_unc = linearModelUncertainty(SECONDS_PER_FRAME * dt,
                                                     y_SMA_opt[0], 0, 0,
                                                     np.sqrt(
                                                         np.diagonal(
                                                             y_SMA_cov))[0], 0)
plt.errorbar(dt, y_squared_average_model,
             yerr=y_squared_average_model_unc, label="Model")
plt.errorbar(dt, all_y_displacement_square_average,
             yerr=all_y_displacement_square_average_unc, label="DATA")
plt.legend()
k_y = slopeToKUnc(y_SMA_opt[0], np.sqrt(np.diagonal(y_SMA_cov))[0])
# print(k_y[0], " ± ", k_y[1])
# print("R^2 - y model:", calculateRSquared(all_y_displacement_square_average,
#                                           y_squared_average_model))

plt.figure(11)
plt.title("r - Squared Displacement Line")
r_square_average_model = linearModel(SECONDS_PER_FRAME * dt, r_SMA_opt[0])
r_square_average_model_unc = linearModelUncertainty(SECONDS_PER_FRAME * dt,
                                                    r_SMA_opt[0], 0, 0,
                                                    np.sqrt(
                                                        np.diagonal(
                                                            r_SMA_cov))[0], 0)
plt.errorbar(dt, r_square_average_model,
             yerr=r_square_average_model_unc, label="Model", fmt='o')
plt.errorbar(dt, r_squared_average,
             yerr=r_squared_average_unc, label="DATA")
plt.legend()
k_r = slopeToKUnc(r_SMA_opt[0], np.sqrt(np.diagonal(r_SMA_cov))[0])
print("r Slope: ", r_SMA_opt[0], " ± ", np.sqrt(r_SMA_cov[0]))
print("K from model of r: ", k_r[0], " ± ", k_r[1])

r_squared_average = np.array(r_squared_average)
print("R^2 of r model:", calculateRSquared(r_squared_average,
                                           r_square_average_model))

print("Deviation of k from the r model: ", calculateDeviation(k, k_r[0]), calculateDeviationError(k, k_r[0], 0, k_r[1]))
r_square_average_model_unc[0] = float('1e-13')
print("Reduced Chi-squared r Model: ", reduced_chi(r_squared_average,
                                                   r_square_average_model,
                                                   r_square_average_model_unc,
                                                   1))


# reduced_chi()

plt.show()
