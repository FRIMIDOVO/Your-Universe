
#ifndef UNITS_H
#define UNITS_H

// ===========================================================================
// Базовые физические константы СИ
// ===========================================================================

#define PHYS_G_SI       6.67430e-11
#define PHYS_R_SI       8.31446
#define PHYS_SOLAR_M_SI 1.98847e30
#define PHYS_KPC_SI     3.08568e19
#define PHYS_MIN_T      10.0f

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

// Производные единицы
#define RHO0 (M0 / (L0 * L0 * L0))
#define U0   (V0 * V0)
#define P0   (M0 * U0 / (L0 * L0 * L0))

// ===========================================================================
// Перевод единиц
// ===========================================================================

#define TO_CODE_M (1.0 / M0)
#define TO_CODE_L (1.0 / L0)
#define TO_CODE_T (1.0 / T0)
#define TO_CODE_V (1.0 / V0)
#define TO_CODE_U (1.0 / U0)

#define TO_SI_M M0
#define TO_SI_L L0
#define TO_SI_T T0
#define TO_SI_V V0
#define TO_SI_U U0

#define KMS_TO_CODE (1000.0 / V0)

// ===========================================================================
// Параметры физической модели
// ===========================================================================

#define SIM_G (float)(PHYS_G_SI * M0 / (L0 * V0 * V0))

#define SIM_EPSILON 0.01f
#define SIM_GAMMA   1.6667f
#define SIM_MU      0.00123f
#define SIM_ALPHA   1.0f
#define SIM_BETA    2.0f

#define SIM_R (PHYS_R_SI / U0)

#define SIM_MIN_U   (SIM_R * PHYS_MIN_T) / (SIM_MU * (SIM_GAMMA - 1))

#endif
