# PerceptronMulticapa

Notebook en Python que implementa un perceptrón multicapa con NumPy. Incluye propagación hacia adelante, retropropagación y experimentos de clasificación con datos de Iris y un conjunto de datos de enfermedad cardíaca.

## Probar la red sin archivos de datos

Abre [MVSyPMC.ipynb](MVSyPMC.ipynb) en Jupyter con NumPy, pandas y Matplotlib. Ejecuta la celda de imports científicos, la que define `Sigmoidal` y `Funcion_Costo`, y luego la que define la clase `Perceptron`. Añade una celda con esta prueba:

```python
np.random.seed(0)
x = np.array([[0.0, 0.0], [1.0, 1.0]])
y = np.eye(2)

p1 = Perceptron(x, [2, 3, 2], 0.1)
costos = p1.train(10, y)
print(len(costos))
```

La salida esperada es `10`, un valor de costo por iteración. Conserva el nombre `p1` porque el método `train` de esta versión lo usa durante el cálculo.

## Datos de los experimentos originales

Los CSV usados en la práctica deben conseguirse por separado. Para volver a cargar los datos en una sesión local, omite las celdas de autenticación de Colab y sustituye las dos rutas de la celda `Leer_Datos` por archivos de tu equipo. El experimento de Iris espera un CSV separado por comas con la columna de clase `variety`. El de enfermedad cardíaca espera un archivo separado por tabulaciones con la columna `target`. Las funciones del notebook esperan que las variables y la clase estén codificadas numéricamente y que la clase sea la última columna.

Los resultados guardados corresponden a la práctica original. La celda de Iris pasa la misma partición como entrenamiento y prueba, así que su exactitud requiere una evaluación con conjuntos separados.
