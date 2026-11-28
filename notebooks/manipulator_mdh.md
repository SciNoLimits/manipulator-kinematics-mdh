```python
import os
import sympy as sp
import numpy as np
from IPython.display import display
import pandas as pd
import roboticstoolbox as rtb
from roboticstoolbox import ET, Robot
import matplotlib.pyplot as plt
%matplotlib widget
```


```python
PARAMS_DIR = os.path.join(os.getcwd(), "../mdh_params")
```


```python
# Define the symbolic variables
alpha, a, theta, d = sp.symbols('alpha a theta d')
```


```python
def mdh_tf(alpha, a, theta, d):
    """
    Compute the Modified Denavit-Hartenberg transformation matrix.

    Parameters:
    alpha : float
        The twist angle (in radians).
    a : float
        The link length.
    theta : float
        The joint angle (in radians).
    d : float
        The link offset.

    Returns:
    tf : sympy.Matrix
        The 4x4 transformation matrix.
    """

    tf = sp.Matrix([
        [sp.cos(theta),               -sp.sin(theta),              0,               a               ],   # type: ignore
        [sp.sin(theta)*sp.cos(alpha), sp.cos(theta)*sp.cos(alpha), -sp.sin(alpha),  -d*sp.sin(alpha)],   # type: ignore
        [sp.sin(alpha)*sp.sin(theta), sp.sin(alpha)*sp.cos(theta), sp.cos(alpha),   d*sp.cos(alpha) ],   # type: ignore
        [0,                           0,                           0,               1               ]
    ])
    
    return tf
```


```python
mdh_tf_mat = mdh_tf(alpha, a, theta, d)
display(mdh_tf_mat)
```


$\displaystyle \left[\begin{matrix}\cos{\left(\theta \right)} & - \sin{\left(\theta \right)} & 0 & a\\\sin{\left(\theta \right)} \cos{\left(\alpha \right)} & \cos{\left(\alpha \right)} \cos{\left(\theta \right)} & - \sin{\left(\alpha \right)} & - d \sin{\left(\alpha \right)}\\\sin{\left(\alpha \right)} \sin{\left(\theta \right)} & \sin{\left(\alpha \right)} \cos{\left(\theta \right)} & \cos{\left(\alpha \right)} & d \cos{\left(\alpha \right)}\\0 & 0 & 0 & 1\end{matrix}\right]$



```python
param_files = os.listdir(PARAMS_DIR)
display(param_files)
```


    ['scara.csv',
     'cylindrical.csv',
     'spherical.csv',
     'articulated.csv',
     'cartesian.csv']



```python
def parse_angle_deg(val):
    """Converts numbers or string expressions in degrees to SymPy radians."""
    # Parse strings (like 'theta1' or 'theta1 + 180') or keep numbers/symbols as-is
    expr = sp.sympify(val)
    
    # If it's a pure number (int/float), convert degrees to radians
    if expr.is_number:
        return sp.rad(expr)
    
    # If it's a symbolic expression (e.g., theta1 + 90), convert any numeric constants to radians
    # Note: If your expressions are just 'theta1', this leaves 'theta1' untouched as a symbol
    return expr.replace(lambda x: x.is_Number and x != 0, lambda x: sp.rad(x))
```


```python
def compute_mdh_transformations(mdh_params):
    """
    Compute the MDH transformation matrices for a given parameter file.

    Parameters:
    mdh_params : DataFrame
        The DataFrame containing the MDH parameters.

    Returns:
    transformations : list of sympy.Matrix
        A list of 4x4 transformation matrices for each link.
    """

    transformations = []
    
    for index, row in mdh_params.iterrows():
        alpha_val = parse_angle_deg(row['alpha'])
        a_val = sp.sympify(row['a'])
        theta_val = parse_angle_deg(row['theta'])
        d_val = sp.sympify(row['d'])
        
        tf = mdh_tf(alpha_val, a_val, theta_val, d_val)
        transformations.append(tf)

        # Display each transformation matrix
        label = sp.MatrixSymbol(f'A{index+1}', 4, 4)
        eq = sp.Eq(label, tf)
        display(eq)
    
    return transformations
```


```python
for param_file in param_files:
    manipulator_name = param_file.split('.')[0]
    print(f"Manipulator: {manipulator_name.capitalize()}")
    mdh_params = pd.read_csv(f"{PARAMS_DIR}/{param_file}")
    display(mdh_params)

    tf_matrices = compute_mdh_transformations(mdh_params)

    T_0_n = sp.eye(4)  # Initialize the overall transformation matrix as identity
    for i, tf in enumerate(tf_matrices):
        T_0_n = sp.simplify(T_0_n * tf)  # Multiply the transformation matrices
    
    label = sp.MatrixSymbol(f'{{}}^{{{0}}}T_{{{i+1}}}', 4, 4)
    eq = sp.Eq(label, T_0_n)
    display(eq)
    print("=" * 75 + "\n" * 2)

```

    Manipulator: Scara



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>theta1</td>
      <td>d1</td>
      <td>R</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>a2</td>
      <td>theta2</td>
      <td>0</td>
      <td>R</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>a3</td>
      <td>0</td>
      <td>0</td>
      <td>F</td>
    </tr>
    <tr>
      <th>3</th>
      <td>180</td>
      <td>0</td>
      <td>0</td>
      <td>d4</td>
      <td>P</td>
    </tr>
  </tbody>
</table>
</div>



$\displaystyle A_{1} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} & - \sin{\left(\theta_{1} \right)} & 0 & 0\\\sin{\left(\theta_{1} \right)} & \cos{\left(\theta_{1} \right)} & 0 & 0\\0 & 0 & 1 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{2} = \left[\begin{matrix}\cos{\left(\theta_{2} \right)} & - \sin{\left(\theta_{2} \right)} & 0 & a_{2}\\\sin{\left(\theta_{2} \right)} & \cos{\left(\theta_{2} \right)} & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{3} = \left[\begin{matrix}1 & 0 & 0 & a_{3}\\0 & 1 & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{4} = \left[\begin{matrix}1 & 0 & 0 & 0\\0 & -1 & 0 & 0\\0 & 0 & -1 & - d_{4}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle {}^{0}T_{4} = \left[\begin{matrix}\cos{\left(\theta_{1} + \theta_{2} \right)} & \sin{\left(\theta_{1} + \theta_{2} \right)} & 0 & a_{2} \cos{\left(\theta_{1} \right)} + a_{3} \cos{\left(\theta_{1} + \theta_{2} \right)}\\\sin{\left(\theta_{1} + \theta_{2} \right)} & - \cos{\left(\theta_{1} + \theta_{2} \right)} & 0 & a_{2} \sin{\left(\theta_{1} \right)} + a_{3} \sin{\left(\theta_{1} + \theta_{2} \right)}\\0 & 0 & -1 & d_{1} - d_{4}\\0 & 0 & 0 & 1\end{matrix}\right]$


    ===========================================================================
    
    
    Manipulator: Cylindrical



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>theta1</td>
      <td>d1</td>
      <td>R</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>d2</td>
      <td>P</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-90</td>
      <td>0</td>
      <td>0</td>
      <td>d3</td>
      <td>P</td>
    </tr>
  </tbody>
</table>
</div>



$\displaystyle A_{1} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} & - \sin{\left(\theta_{1} \right)} & 0 & 0\\\sin{\left(\theta_{1} \right)} & \cos{\left(\theta_{1} \right)} & 0 & 0\\0 & 0 & 1 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{2} = \left[\begin{matrix}1 & 0 & 0 & 0\\0 & 1 & 0 & 0\\0 & 0 & 1 & d_{2}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{3} = \left[\begin{matrix}1 & 0 & 0 & 0\\0 & 0 & 1 & d_{3}\\0 & -1 & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle {}^{0}T_{3} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} & 0 & - \sin{\left(\theta_{1} \right)} & - d_{3} \sin{\left(\theta_{1} \right)}\\\sin{\left(\theta_{1} \right)} & 0 & \cos{\left(\theta_{1} \right)} & d_{3} \cos{\left(\theta_{1} \right)}\\0 & -1 & 0 & d_{1} + d_{2}\\0 & 0 & 0 & 1\end{matrix}\right]$


    ===========================================================================
    
    
    Manipulator: Spherical



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>theta1</td>
      <td>d1</td>
      <td>R</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-90</td>
      <td>0</td>
      <td>theta2</td>
      <td>0</td>
      <td>R</td>
    </tr>
    <tr>
      <th>2</th>
      <td>90</td>
      <td>0</td>
      <td>0</td>
      <td>d3</td>
      <td>P</td>
    </tr>
  </tbody>
</table>
</div>



$\displaystyle A_{1} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} & - \sin{\left(\theta_{1} \right)} & 0 & 0\\\sin{\left(\theta_{1} \right)} & \cos{\left(\theta_{1} \right)} & 0 & 0\\0 & 0 & 1 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{2} = \left[\begin{matrix}\cos{\left(\theta_{2} \right)} & - \sin{\left(\theta_{2} \right)} & 0 & 0\\0 & 0 & 1 & 0\\- \sin{\left(\theta_{2} \right)} & - \cos{\left(\theta_{2} \right)} & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{3} = \left[\begin{matrix}1 & 0 & 0 & 0\\0 & 0 & -1 & - d_{3}\\0 & 1 & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle {}^{0}T_{3} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} \cos{\left(\theta_{2} \right)} & - \sin{\left(\theta_{1} \right)} & \sin{\left(\theta_{2} \right)} \cos{\left(\theta_{1} \right)} & d_{3} \sin{\left(\theta_{2} \right)} \cos{\left(\theta_{1} \right)}\\\sin{\left(\theta_{1} \right)} \cos{\left(\theta_{2} \right)} & \cos{\left(\theta_{1} \right)} & \sin{\left(\theta_{1} \right)} \sin{\left(\theta_{2} \right)} & d_{3} \sin{\left(\theta_{1} \right)} \sin{\left(\theta_{2} \right)}\\- \sin{\left(\theta_{2} \right)} & 0 & \cos{\left(\theta_{2} \right)} & d_{1} + d_{3} \cos{\left(\theta_{2} \right)}\\0 & 0 & 0 & 1\end{matrix}\right]$


    ===========================================================================
    
    
    Manipulator: Articulated



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>theta1</td>
      <td>d1</td>
      <td>R</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-90</td>
      <td>0</td>
      <td>theta2</td>
      <td>0</td>
      <td>R</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>a2</td>
      <td>theta3</td>
      <td>0</td>
      <td>R</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>a3</td>
      <td>0</td>
      <td>0</td>
      <td>F</td>
    </tr>
  </tbody>
</table>
</div>



$\displaystyle A_{1} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} & - \sin{\left(\theta_{1} \right)} & 0 & 0\\\sin{\left(\theta_{1} \right)} & \cos{\left(\theta_{1} \right)} & 0 & 0\\0 & 0 & 1 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{2} = \left[\begin{matrix}\cos{\left(\theta_{2} \right)} & - \sin{\left(\theta_{2} \right)} & 0 & 0\\0 & 0 & 1 & 0\\- \sin{\left(\theta_{2} \right)} & - \cos{\left(\theta_{2} \right)} & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{3} = \left[\begin{matrix}\cos{\left(\theta_{3} \right)} & - \sin{\left(\theta_{3} \right)} & 0 & a_{2}\\\sin{\left(\theta_{3} \right)} & \cos{\left(\theta_{3} \right)} & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{4} = \left[\begin{matrix}1 & 0 & 0 & a_{3}\\0 & 1 & 0 & 0\\0 & 0 & 1 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle {}^{0}T_{4} = \left[\begin{matrix}\cos{\left(\theta_{1} \right)} \cos{\left(\theta_{2} + \theta_{3} \right)} & - \sin{\left(\theta_{2} + \theta_{3} \right)} \cos{\left(\theta_{1} \right)} & - \sin{\left(\theta_{1} \right)} & \left(a_{2} \cos{\left(\theta_{2} \right)} + a_{3} \cos{\left(\theta_{2} + \theta_{3} \right)}\right) \cos{\left(\theta_{1} \right)}\\\sin{\left(\theta_{1} \right)} \cos{\left(\theta_{2} + \theta_{3} \right)} & - \sin{\left(\theta_{1} \right)} \sin{\left(\theta_{2} + \theta_{3} \right)} & \cos{\left(\theta_{1} \right)} & \left(a_{2} \cos{\left(\theta_{2} \right)} + a_{3} \cos{\left(\theta_{2} + \theta_{3} \right)}\right) \sin{\left(\theta_{1} \right)}\\- \sin{\left(\theta_{2} + \theta_{3} \right)} & - \cos{\left(\theta_{2} + \theta_{3} \right)} & 0 & - a_{2} \sin{\left(\theta_{2} \right)} - a_{3} \sin{\left(\theta_{2} + \theta_{3} \right)} + d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$


    ===========================================================================
    
    
    Manipulator: Cartesian



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>90</td>
      <td>d1</td>
      <td>P</td>
    </tr>
    <tr>
      <th>1</th>
      <td>90</td>
      <td>0</td>
      <td>90</td>
      <td>d2</td>
      <td>P</td>
    </tr>
    <tr>
      <th>2</th>
      <td>90</td>
      <td>0</td>
      <td>0</td>
      <td>d3</td>
      <td>P</td>
    </tr>
  </tbody>
</table>
</div>



$\displaystyle A_{1} = \left[\begin{matrix}0 & -1 & 0 & 0\\1 & 0 & 0 & 0\\0 & 0 & 1 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{2} = \left[\begin{matrix}0 & -1 & 0 & 0\\0 & 0 & -1 & - d_{2}\\1 & 0 & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle A_{3} = \left[\begin{matrix}1 & 0 & 0 & 0\\0 & 0 & -1 & - d_{3}\\0 & 1 & 0 & 0\\0 & 0 & 0 & 1\end{matrix}\right]$



$\displaystyle {}^{0}T_{3} = \left[\begin{matrix}0 & 1 & 0 & d_{2}\\0 & 0 & 1 & d_{3}\\1 & 0 & 0 & d_{1}\\0 & 0 & 0 & 1\end{matrix}\right]$


    ===========================================================================
    
    


# Peter Corke's Robotics Toolbox Implementation


```python
scara_df = pd.read_csv(os.path.join(PARAMS_DIR, "scara.csv"))

display(scara_df)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>a</th>
      <th>theta</th>
      <th>d</th>
      <th>joint_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>0</td>
      <td>theta1</td>
      <td>d1</td>
      <td>R</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>a2</td>
      <td>theta2</td>
      <td>0</td>
      <td>R</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0</td>
      <td>a3</td>
      <td>0</td>
      <td>0</td>
      <td>F</td>
    </tr>
    <tr>
      <th>3</th>
      <td>180</td>
      <td>0</td>
      <td>0</td>
      <td>d4</td>
      <td>P</td>
    </tr>
  </tbody>
</table>
</div>



```python
scara_values = {
    'a2': 1.0,
    'a3': 0.8,
    'd1': 0.3,
    'd4': 0.2
}
```


```python
def mdh_row_to_ets(row, values, joint_index=0):

    """
    Convert a row of MDH parameters to an Elementary Transform (ET).

    Parameters:
    row : Series
        A row from the MDH parameters DataFrame.
    values : dict
        A dictionary containing the actual values for symbolic parameters.

    Returns:
    et : ET
        The corresponding Elementary Transform.
    """

    joint_type = row['joint_type'].strip().upper()

    # Convert fixed parameters into numerical values
    alpha = float(parse_angle_deg(row['alpha']).subs(values))
    a = float(sp.sympify(row['a']).subs(values))

    if joint_type == 'R':
        d = float(sp.sympify(row['d']).subs(values))
        

        return (
            ET.tx(a)
            * ET.Rx(alpha)
            * ET.Rz(jindex=joint_index)
            * ET.tz(d)
        )

    elif joint_type == 'P':
        theta = float(parse_angle_deg(row['theta']).subs(values))

        return (
            ET.tx(a)
            * ET.Rx(alpha)
            * ET.Rz(theta)
            * ET.tz(jindex=joint_index)
        )

    elif joint_type == 'F':
        theta = float(parse_angle_deg(row['theta']).subs(values))
        d = float(sp.sympify(row['d']).subs(values))

        return (
            ET.tx(a)
            * ET.Rx(alpha)
            * ET.Rz(theta)
            * ET.tz(d)
        )

    else:
        raise ValueError(f"Unknown joint type: {joint_type}")
```


```python
scara_ets = None
joint_index = 0

for _, row in scara_df.iterrows():

    joint_type = row['joint_type'].strip().upper()

    row_ets = mdh_row_to_ets(
        row,
        scara_values,
        joint_index
    )

    if scara_ets is None:
        scara_ets = row_ets
    else:
        scara_ets = scara_ets * row_ets

    if joint_type in ['R', 'P']:
        joint_index += 1
```


```python
scara_robot = rtb.Robot(scara_ets, name="SCARA") #type: ignore

print(scara_robot)
print("Number of joints:", scara_robot.n)
```

    Robot: SCARA, 3 joints (RRP)
    ┌──────┬────────┬───────┬────────┬────────────────────────────────────────────────────────────────────────────────┐
    │ link │  link  │ joint │ parent │                              ETS: parent to link                               │
    ├──────┼────────┼───────┼────────┼────────────────────────────────────────────────────────────────────────────────┤
    │    0 │ link0  │     0 │ BASE   │ tx(0) ⊕ Rx(0°) ⊕ Rz(q0)                                                        │
    │    1 │ link1  │     1 │ link0  │ tz(0.3) ⊕ tx(1) ⊕ Rx(0°) ⊕ Rz(q1)                                              │
    │    2 │ @link2 │     2 │ link1  │ tz(0) ⊕ tx(0.8) ⊕ Rx(0°) ⊕ Rz(0°) ⊕ tz(0) ⊕ tx(0) ⊕ Rx(180°) ⊕ Rz(0°) ⊕ tz(q2) │
    └──────┴────────┴───────┴────────┴────────────────────────────────────────────────────────────────────────────────┘
    
    Number of joints: 3



```python
q_scara = [
    np.deg2rad(0),
    np.deg2rad(190),
    1
]

T_toolbox = scara_robot.fkine(q_scara)

print(T_toolbox)
scara_robot.plot(q_scara, block=False, name="SCARA Robot", shadow=False)
```



```python
scara_robot.links[2].qlim = [0.0, 0.5]  # [min_extension, max_extension] in meters

from swift import Swift
from IPython.display import IFrame

env = Swift()
env.launch(realtime=True, browser="none", port=52000)
env.add(scara_robot)

scara_robot.q = q_scara
env.step()

# Display Swift directly inside your VS Code notebook cell
IFrame(src="http://localhost:52000", width="100%", height=500)


```

    
    Could not open specified browser, using default instead
    






<iframe
    width="100%"
    height="500"
    src="http://localhost:52000"
    frameborder="0"
    allowfullscreen
    referrerpolicy="strict-origin-when-cross-origin"

></iframe>





```python
scara_subs = {
    sp.Symbol('theta1'): sp.rad(30),
    sp.Symbol('theta2'): sp.rad(45),
    sp.Symbol('a2'): 1.0,
    sp.Symbol('a3'): 0.8,
    sp.Symbol('d1'): 0.3,
    sp.Symbol('d4'): 0.1
}

T_manual = sp.eye(4)

for _, row in scara_df.iterrows():

    alpha = parse_angle_deg(row['alpha'])
    a = sp.sympify(row['a'])
    theta = parse_angle_deg(row['theta'])
    d = sp.sympify(row['d'])

    A = mdh_tf(alpha, a, theta, d)

    T_manual = T_manual * A

T_manual = T_manual.subs(scara_subs).evalf()

display(T_manual)
```


$\displaystyle \left[\begin{matrix}0.258819045102521 & 0.965925826289068 & 0 & 1.07308063986646\\0.965925826289068 & -0.258819045102521 & 0 & 1.27274066103125\\0 & 0 & -1.0 & 0.2\\0 & 0 & 0 & 1.0\end{matrix}\right]$



```python
T_manual_np = np.array(T_manual, dtype=float)
T_toolbox_np = T_toolbox.A

difference = np.abs(T_manual_np - T_toolbox_np)

print("Maximum absolute error:", np.max(difference))
```

    Maximum absolute error: 2.220446049250313e-16



```python
q_start = np.array([0, 0, 0])

q_end = np.array([
    np.deg2rad(60),
    np.deg2rad(-45),
    0.5
])

trajectory = rtb.jtraj(q_start, q_end, 60)

print("Trajectory shape:", trajectory.q.shape)

scara_robot.plot(
    trajectory.q,
    backend="pyplot",
    dt=0.05
)
```

    Trajectory shape: (60, 3)



    
![svg](manipulator_mdh_files/manipulator_mdh_19_1.svg)
    





    PyPlot3D backend, t = 2.9999999999999973, scene:
      robot: Text(0.0, 0.0, 'SCARA')


