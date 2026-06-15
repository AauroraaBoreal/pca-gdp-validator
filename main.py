import sys
import pandas as pd

from modules.modulo1_carga import cargar_csv
from modules.modulo3_anomalias import detectar_anomalias
from modules.modulo4_base_datos import crear_tablas, guardar_jugador, guardar_validacion, guardar_anomalias
from modules.modulo5_reportes import mostrar_reportes


def clasificar_eventos_sin_rf(df):
    """
    Crea la columna 'clasificacion' sin usar Random Forest.
    Esta columna es necesaria para los reportes.
    """
    df = df.copy()

    df["clasificacion"] = "jugada_normal"

    # Recarga: sube balance sin apuesta ni ganancia
    df.loc[
        (df["BalanceChange"] > 0) &
        (df["TotalBet"] == 0) &
        (df["TotalWin"] == 0),
        "clasificacion"
    ] = "recarga"

    # Retiro: cae balance sin apuesta ni ganancia
    df.loc[
        (df["BalanceChange"] < 0) &
        (df["TotalBet"] == 0) &
        (df["TotalWin"] == 0),
        "clasificacion"
    ] = "retiro"

    # Jackpot
    df.loc[
        (df["TotalJPWin"].fillna(0) > 0),
        "clasificacion"
    ] = "jackpot"

    # Ganancia alta
    df.loc[
        (df["ratio_ganancia"] >= 26) &
        (df["TotalJPWin"].fillna(0) == 0),
        "clasificacion"
    ] = "ganancia_alta"

    # Ganancia media
    df.loc[
        (df["ratio_ganancia"] >= 11) &
        (df["ratio_ganancia"] < 26) &
        (df["TotalJPWin"].fillna(0) == 0),
        "clasificacion"
    ] = "ganancia_media"

    # Ganancia normal
    df.loc[
        (df["ratio_ganancia"] > 0) &
        (df["ratio_ganancia"] < 11) &
        (df["TotalJPWin"].fillna(0) == 0),
        "clasificacion"
    ] = "ganancia_normal"

    return df


def clasificar_jugada_por_ia(row):
    """
    Clasificación final usando el resultado del modelo no supervisado.
    """
    if row.get("es_anomalia") == True:
        tipo = row.get("tipo_anomalia")

        if pd.notna(tipo) and str(tipo).strip() != "":
            return tipo

        score = row.get("anomalia_score", 0)

        if score <= -0.15:
            return "anomalia_alta"
        elif score <= -0.08:
            return "anomalia_media"
        else:
            return "anomalia_baja"

    return "normal"


def agregar_clasificacion_ia(df):
    df = df.copy()
    df["clasificacion_ia"] = df.apply(clasificar_jugada_por_ia, axis=1)
    return df


def procesar_csv(ruta_archivo):
    print("\n" + "=" * 60)
    print("GDP VALIDATOR — SISTEMA DE VALIDACIÓN INTELIGENTE")
    print("=" * 60)

    df = cargar_csv(ruta_archivo)

    print("Clasificando eventos operativos sin Random Forest...")
    df = clasificar_eventos_sin_rf(df)

    print("Detectando anomalías con PCA + Isolation Forest...")
    df, _ = detectar_anomalias(df)

    print("Agregando clasificación IA...")
    df = agregar_clasificacion_ia(df)

    resultado, reporte_whatsapp, reporte_qa = mostrar_reportes(df)

    crear_tablas()
    guardar_jugador(df)
    validacion_id = guardar_validacion(df, resultado, reporte_whatsapp)
    anomalias = df[df["es_anomalia"] == True]
    guardar_anomalias(anomalias, validacion_id)

    print("\n✅ Proceso completado.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 main.py <ruta_del_csv>")
        print("Ejemplo: python3 main.py data/10069.csv")
        sys.exit(1)

    ruta = sys.argv[1]
    procesar_csv(ruta)