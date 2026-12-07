#ifndef UNITS_H
#define UNITS_H

// ===========================================================================
// Базовые физические константы СИ
// ===========================================================================

#define PHYS_G_SI          6.67430e-11
#define PHYS_R_SI          8.31446
#define PHYS_KB_SI         1.380649e-23
#define PHYS_MP_SI         1.67262192369e-27
#define PHYS_SOLAR_M_SI    1.98847e30
#define PHYS_KPC_SI        3.08568e19

#define PHYS_MIN_T         10.0f

// Перевод единиц CGS -> SI
#define PHYS_ERG_TO_J      1.0e-7
#define PHYS_CM_TO_M       1.0e-2

// ===========================================================================
// Масштабы кодовой системы
// ===========================================================================

// Масса: 10^10 масс Солнца
// Длина: 1 килопарсек
// Скорость: 100 км/с

#define M0 (1.0e10 * PHYS_SOLAR_M_SI)
#define L0 PHYS_KPC_SI
#define V0 1.0e5
#define T0 (L0 / V0)

// Производные единицы СИ
#define RHO0 (M0 / (L0 * L0 * L0))
#define U0   (V0 * V0)
#define P0   (M0 * U0 / (L0 * L0 * L0))

// ===========================================================================
// Перевод единиц
// ===========================================================================

// SI -> кодовая система
#define TO_CODE_M (1.0 / M0)
#define TO_CODE_L (1.0 / L0)
#define TO_CODE_T (1.0 / T0)
#define TO_CODE_V (1.0 / V0)
#define TO_CODE_U (1.0 / U0)

// Кодовая система -> SI
#define TO_SI_M M0
#define TO_SI_L L0
#define TO_SI_T T0
#define TO_SI_V V0
#define TO_SI_U U0

#define KMS_TO_CODE (1000.0 / V0)

// ===========================================================================
// Параметры физической модели
// ===========================================================================

#define SIM_G ((float)(PHYS_G_SI * M0 / (L0 * V0 * V0)))

#define SIM_EPSILON 0.01f
#define SIM_GAMMA   1.6667f
#define SIM_MU      0.00123f
#define SIM_ALPHA   1.0f
#define SIM_BETA    2.0f

// Газовая постоянная в кодовых единицах.
// SIM_MU в текущей модели используется в формуле SIM_MIN_U;
// её физический смысл следует сохранять согласованным с EOS.
#define SIM_R (PHYS_R_SI / U0)

#define SIM_MIN_U ((SIM_R * PHYS_MIN_T) / (SIM_MU * (SIM_GAMMA - 1.0f)))



// ===========================================================================
// Радиационное охлаждение
//
// Исходные формулы охлаждения заданы в CGS.
// Все коэффициенты автоматически переводятся в кодовую систему.
// Температура в формулах остаётся в Кельвинах.
// ===========================================================================

// ---------------------------------------------------------------------------
// Состав газа
// ---------------------------------------------------------------------------

// По документу: X_H = 1
#define COOL_X_H 1.0

// Средняя молекулярная масса в единицах массы протона.
// mu = 1 / (1 + X_H)
#define COOL_MU (1.0 / (1.0 + COOL_X_H))

// Условная степень ионизации
#define COOL_IONIZATION 0.5

// ---------------------------------------------------------------------------
// Исходные коэффициенты охлаждения в CGS
//
// Размерность: erg * cm^3 / s
// ---------------------------------------------------------------------------

#define COOL_LAMBDA_E_CGS 7.5e-19
#define COOL_LAMBDA_I_CGS 1.27e-21
#define COOL_LAMBDA_2_CGS 8.7e-27
#define COOL_LAMBDA_F_CGS (1.42e-27 * 1.2)

// ---------------------------------------------------------------------------
// Перевод CGS -> SI
//
// 1 erg * cm^3 / s = 1e-13 J * m^3 / s
// ---------------------------------------------------------------------------

#define COOL_CGS_TO_SI 1.0e-13

#define COOL_LAMBDA_E_SI (COOL_LAMBDA_E_CGS * COOL_CGS_TO_SI)
#define COOL_LAMBDA_I_SI (COOL_LAMBDA_I_CGS * COOL_CGS_TO_SI)
#define COOL_LAMBDA_2_SI (COOL_LAMBDA_2_CGS * COOL_CGS_TO_SI)
#define COOL_LAMBDA_F_SI (COOL_LAMBDA_F_CGS * COOL_CGS_TO_SI)

// ---------------------------------------------------------------------------
// Перевод SI -> кодовая система
//
// [Lambda] = J * m^3 / s
//
// Lambda_code = Lambda_SI * T0 / (M0 * U0 * L0^3)
// ---------------------------------------------------------------------------

#define COOL_LAMBDA_SI_TO_CODE \
    (T0 / (M0 * U0 * L0 * L0 * L0))

#define COOL_LAMBDA_E (COOL_LAMBDA_E_SI * COOL_LAMBDA_SI_TO_CODE)

#define COOL_LAMBDA_I (COOL_LAMBDA_I_SI * COOL_LAMBDA_SI_TO_CODE)

#define COOL_LAMBDA_2 (COOL_LAMBDA_2_SI * COOL_LAMBDA_SI_TO_CODE)

#define COOL_LAMBDA_F (COOL_LAMBDA_F_SI * COOL_LAMBDA_SI_TO_CODE)

#define COOL_WEIGHT_EI (COOL_IONIZATION * (1.0 - COOL_IONIZATION))

#define COOL_WEIGHT_RF (COOL_IONIZATION * COOL_IONIZATION)

// ---------------------------------------------------------------------------
// Перевод внутренней энергии в температуру
//
// T = (gamma - 1) * mu * mp * u / kB
//
// u_code переводится в SI через U0.
// T = COOL_TEMP_FACTOR * u_code
// ---------------------------------------------------------------------------

#define COOL_TEMP_FACTOR \
    ((SIM_GAMMA - 1.0) * COOL_MU * PHYS_MP_SI * U0 / PHYS_KB_SI)

// ---------------------------------------------------------------------------
// Концентрация водорода
//
// По документу:
// n_H = rho / (2 * mp)
//
// rho_code -> SI через RHO0
// n_H_code = n_H_SI * L0^3
//
// n_H_code = rho_code * M0 / (2 * mp)
// ---------------------------------------------------------------------------

#define COOL_NH_FACTOR \
    (M0 / (2.0 * PHYS_MP_SI))

// ---------------------------------------------------------------------------
// Нижняя граница температуры
// ---------------------------------------------------------------------------

#define COOLING_MIN_T PHYS_MIN_T

#endif // UNITS_H
