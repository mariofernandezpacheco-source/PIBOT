# debug_feature_engineering.py
from pathlib import Path

# Asegúrate de que los imports apunten a tus utils y settings
from settings import S
from utils.A_data_loader import load_data  # Usamos el mismo loader que el bot
from utils.B_feature_engineering import add_technical_indicators, load_context_data


def debug_run():
    """
    Esta función aísla y prueba el proceso de ingeniería de características.
    """
    # --- CONFIGURACIÓN DE LA PRUEBA ---
    TICKER_A_PROBAR = "AAPL"  # Elige un ticker que sepas que tiene CSV
    TIMEFRAME = S.timeframe_default
    DATA_PATH = Path(S.data_path)
    # ------------------------------------

    print("=============================================")
    print(f"🕵️  INICIANDO DEBUG PARA: {TICKER_A_PROBAR} ({TIMEFRAME})")
    print("=============================================\n")

    # 1. Cargar datos de contexto (VIX y SPY)
    print("--- PASO 1: Cargando datos de contexto (VIX y SPY) ---")
    context_data = load_context_data(TIMEFRAME, DATA_PATH)

    if "vix" in context_data:
        print("✅ VIX cargado. Últimas 5 filas:")
        print(context_data["vix"].tail())
        print(f"   Tipo de dato de 'date': {context_data['vix']['date'].dtype}\n")
    else:
        print("❌ VIX no se pudo cargar.\n")

    if "spy" in context_data:
        print("✅ SPY cargado. Últimas 5 filas:")
        print(context_data["spy"].tail())
        print(f"   Tipo de dato de 'date': {context_data['spy']['date'].dtype}\n")
    else:
        print("❌ SPY no se pudo cargar.\n")

    # 2. Cargar datos del ticker principal
    print(f"--- PASO 2: Cargando datos de '{TICKER_A_PROBAR}' ---")
    df_ticker = load_data(
        ticker=TICKER_A_PROBAR, timeframe=TIMEFRAME, use_local=True, base_path=DATA_PATH
    )

    if df_ticker is None or df_ticker.empty:
        print(f"❌ No se pudieron cargar los datos para {TICKER_A_PROBAR}. Abortando.")
        return

    print(f"✅ {TICKER_A_PROBAR} cargado. Últimas 5 filas:")
    print(df_ticker.tail())
    print(f"   Tipo de dato de 'date': {df_ticker['date'].dtype}\n")

    # 3. Aplicar la ingeniería de características
    print("--- PASO 3: Aplicando add_technical_indicators ---")
    df_final = add_technical_indicators(df_ticker, context_data)

    # 4. Analizar el resultado
    print("\n--- PASO 4: Analizando el DataFrame final ---")

    # Busca las columnas que deberían haberse añadido desde el contexto
    context_cols_final = [
        c for c in df_final.columns if "spy_" in c or "vix_" in c or "relative_" in c
    ]

    if not context_cols_final:
        print("❌ ¡ERROR CRÍTICO! No se ha añadido ninguna columna de contexto al DataFrame final.")
    else:
        print(f"✅ Se encontraron las siguientes columnas de contexto: {context_cols_final}")
        print("Mostrando las últimas 5 filas SÓLO de estas columnas:")

        # Comprobar si las columnas tienen valores nulos (NaN)
        final_context_df = df_final.tail()[context_cols_final]
        print(final_context_df)

        if final_context_df.isnull().values.any():
            print("\n⚠️ ¡ATENCIÓN! Hay valores nulos (NaN) en las columnas de contexto.")
            print(
                "   Esto significa que la unión de datos por fecha (`merge_asof`) probablemente falló."
            )
        else:
            print("\n✅ ¡ÉXITO! Las columnas de contexto se han añadido y contienen datos.")

    print("\n=============================================")
    print("🕵️  DEBUG FINALIZADO")
    print("=============================================\n")


if __name__ == "__main__":
    debug_run()
