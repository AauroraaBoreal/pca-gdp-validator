# PCA + IsolationForest


## Objetivo

Agregar PCA al detector de anomalías sin perder el propósito principal del sistema: validar jugadas anómalas con criterios explicables.

El flujo es:

```text
CSV limpio
→ features numéricas
→ StandardScaler
→ PCA conservando 95% de varianza
→ IsolationForest
→ score/anomalía del modelo
→ reglas de negocio explicables
→ resultado final
```

## Qué cambia

1. Se agrega `StandardScaler` antes de PCA.
2. Se agrega `PCA(n_components=0.95)` para conservar el 95% de la varianza.
3. Se mantiene `IsolationForest` como modelo de detección.
4. Se mantienen las reglas de negocio de jackpots y ratios altos.
5. Se agrega `es_anomalia_modelo` para saber qué detectó el modelo.
6. Se agrega `es_anomalia_reglas` para saber qué detectaron las reglas.
7. El resultado final `es_anomalia` puede combinar ambos criterios.

## Archivo de modelo

Se guarda como:

```text
modelo_anomalias_pca.pkl
```

Esto evita cargar accidentalmente el modelo antiguo `modelo_anomalias.pkl` que no tenía PCA.

## Nota importante

Si quieres que PCA solo calcule el score pero no influya en la decisión final, cambia esta línea dentro de `modulo3_anomalias.py`:

```python
USAR_MODELO_EN_DECISION_FINAL = True
```

por:

```python
USAR_MODELO_EN_DECISION_FINAL = False
```
