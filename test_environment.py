import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

print("Python environment is working!")
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

x = np.array([1, 2, 3, 4, 5])
print("Mean:", x.mean())

plt.plot(x)
plt.title("My first Python test")
plt.show()