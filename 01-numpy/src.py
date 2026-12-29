import numpy as np

# %% [markdown]
# # NumPy Basics: Arrays and Vectorized Computation
#
# NumPy = Numerical Python
#
# It aims to provide array computing tools. It has an implementation of `ndarray`, which is a multi-dimensional array with fast arithmetic operations, linear algebra, and a C API for connecting NumPy with libraries written in C, C++.
#
# It's designed for **efficiency** on large arrays of data:
# - It's internally a contiguous block of memory, unlike Python's built-in `list` type.
# - NumPy performs complex computations on entire arrays without `for` loops.

# %%
my_arr = np.arange(1_000_000)
my_list = list(range(1_000_000))
%timeit my_arr2 = my_arr * 2
%timeit my_list2 = [x * 2 for x in my_list]
# %% [markdown]
# The results are 820us for array operations and 39.8ms for list operations, and the syntax is way cleaner too.

# %% [markdown]
# ## The NumPy ndarray: A Multidimensional Array Object
#
# NumPy enables batch computations with similar syntax to Python objects.

# %%
data = np.array([[1.5, -0.1, 3], [0, -3, 6.5]])
data

# %%
data * 10 # multiply all by 10
data + data # add data to itself. it matches by cell. same as data * 2

# %% [markdown]
# Each ndarray must have the same type, which you can get with `data.dtype`.
#
# It also has a shape, which is a tuple indicating the size of each dimension.
#
# Use `.ndim` for the number of dimensions.

# %%
data.shape

# %%
data.dtype

# %% [markdown]
# ### Creating ndarrays
#
# The first way is using `np.array`, which takes a sequence as input.

# %%
data1 = [6, 7.5, 8, 0, 1]
arr1 = np.array(data1)
arr1

# %%
data2 = [[1,2,3,4], [5,6,7,8]]
arr2 = np.array(data2)
arr2

# %% [markdown]
# Note that it tries to infer a good type from the array it creates.

# %%
arr1.dtype # float64
arr2.dtype # int64

# %% [markdown]
# Other ways include:
# 1. `np.zeros` -> all zeros
# 2. `np.ones` -> all ones
# 3. `np.empty` -> data not initialized
#
# Pass a tuple for the shape for all 3.

# %%
np.zeros((2, 3))
np.ones(10)
np.empty((2, 3, 2))

# %% [markdown]
# ### Data Types for ndarrays
#
# The type used by ndarray is used to infer the bytes in the memory [like usual, but no compiler is the diff I think].
#
# You can use the `astype` method to cast the dtype to another.

# %%
arr1.dtype
int_arr1 = arr1.astype(np.int64)
int_arr1.dtype
int_arr1

# %% [markdown]
# Note that the `string_` dtype (yes, it has a `_`) has a fixed memory size, and data may truncate without warning. Pandas has more intuitive out-of-the-box behavior for non-numerical data.
#
# NOTE: NumPy 2.0 removed the name `string_`. Use `bytes_` instead.

# %%
numeric_strings = np.array(["1.25", "-9.6", "42"], dtype=np.bytes_)

numeric_strings.astype(float)
np.array([ 1.25, -9.6 , 42.  ])

# %% [markdown]
# Note that `astype` always creates a new copy, even if the new data type is the same as the old one.

# %% [markdown]
# ### Arithmetic with NumPy Arrays
#
# NumPy uses a technique called vectorization: you write operations on whole arrays, without Python `for` loops. The loops run in fast compiled code instead [which can also use one CPU instruction to carry out multiple additions on a contiguous memory block (SIMD). Contiguous memory helps here, and also gives fast sequential access]. NumPy itself does not use the GPU.

# %%
arr = np.array([[1., 2., 3.], [4., 5., 6.]])
arr
arr * arr
arr - arr
1 / arr
arr ** 2

# %% [markdown]
# Comparisons between arrays of the same size yield Boolean arrays.

# %%
arr2 = np.array([[0., 4., 1.], [7., 2., 12.]])
arr2

arr2 > arr

# %% [markdown]
# ### Basic Indexing and Slicing
#
# One-dimensional arrays are simple; on the surface they act like Python lists.

# %%
arr = np.arange(10)
arr

arr[5]
arr[5:8] # from index 5 up to but not including 8=>[5,6,7]

# %%
arr[5:8] = 12 # Called a broadcast operation
arr

# %% [markdown]
# Note that a slice is a view of the original ndarray: a new array object that shares the same data. We didn't copy the data.

# %%
arr_slice = arr[5:8]
arr_slice[1] = 12345
arr

# %% [markdown]
# To copy instead, use the `.copy()` method.

# %% [markdown]
# With multidimensional arrays, if you omit later indices, the returned object will be a lower-dimensional ndarray consisting of all the data along the higher dimensions.

# %%
arr3d = np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

arr3d[0]
old_values = arr3d[0].copy() # don't forget copy
arr3d[0] = 42
arr3d
arr3d[0] = old_values

# %% [markdown]
# Similarly, `arr3d[1, 0]` gives all the values whose indices start with `(1, 0)`, forming a one-dimensional array.

# %%
arr3d[1, 0]

# %% [markdown]
# #### Indexing with slices

# %%
arr2d = np.array([[1, 2, 3],
       [4, 5, 6],
       [7, 8, 9]])
arr2d[:2]
arr2d[:2,1:]

# %% [markdown]
# You can always mix indexing and slicing.
#
# To get the second row, but only the first two columns, use:

# %%
lower_dim_slice = arr2d[1, :2]
lower_dim_slice
lower_dim_slice.shape

# %% [markdown]
# A slice keeps its dimension, an integer index removes it. So `:1` and `0` select the same column, but the shapes are different.

# %%
arr2d[:, :1].shape # (3, 1), still 2 dimensions
arr2d[:, 0].shape # (3,), only 1 dimension

# %% [markdown]
# You can assign to a 2D slice too. It changes every item in the selection (and the original, because a slice is a view).

# %%
arr2d_copy = arr2d.copy() # copy, to keep arr2d as it is
arr2d_copy[:2, 1:] = 0
arr2d_copy
# [[1 0 0]
#  [4 0 0]
#  [7 8 9]]

# %% [markdown]
# ### Boolean Indexing
#
# You can also index using a boolean array. For every `True` value, you will get that value in the output.

# %%
names = np.array(["Bob", "Joe", "Will", "Bob", "Will", "Joe", "Joe"])
names == "Bob"

# %% [markdown]
# Now you have a boolean array, use it to build the output.

# %%
data = np.array([[4, 7], [0, 2], [-5, 6], [0, 0], [1, 2],[-12, -4], [3, 4]])
data[names == "Bob", 1]

# %% [markdown]
# To select everything but Bob, either use `~` or `!=` (but not the keyword `not` in Python).

# %%
data[~(names == "Bob")]
data[names != "Bob"]

# %% [markdown]
# To combine conditions, use `&` (and) and `|` (or). The keywords `and` / `or` don't work with boolean arrays.
#
# The parentheses are necessary, because `&` and `|` run before `==` and `<`.

# %%
mask = (names == "Bob") | (names == "Will")
data[mask]
data[(names == "Bob") & (data[:, 0] > 0)] # [[4 7]]

# %% [markdown]
# Selecting with a mask gives a copy, not a view. Changing the result doesn't change the original.

# %%
bob_rows = data[names == "Bob"]
bob_rows[:] = 100
data # still the same

# %% [markdown]
# But assigning directly with a mask does change the array. For example, set all negative values to 0:

# %%
data_copy = data.copy() # copy, to keep data as it is
data_copy[data_copy < 0] = 0
data_copy

# %% [markdown]
# ### Fancy Indexing
#
# NOTE: this always creates a new array, unlike normal slicing.
#
# Basically, indexing using integer arrays.

# %%
arr = np.zeros((8, 4))
for i in range(8):
  arr[i] = i
arr

# %%
arr[[4, 3, 0, 6]]

# %% [markdown]
# Mmm, what did this do? It mapped each number in the fancy index list to the array that has that index.
#
# Passing multiple index arrays is different: it selects a one-dimensional array of elements corresponding to each tuple of indices.

# %%
arr = np.arange(32).reshape((8, 4))
arr
arr[[1, 5, 7, 2], [0, 3, 1, 2]]

# %% [markdown]
# How? In the 1th-indexed array, we only got the 0th value; in the 5th-indexed, we got the 3rd-indexed only.
#
# In other words, we selected the items `(1, 0)`, `(5, 3)`, `(7, 1)`, and `(2, 2)`.

# %% [markdown]
# You expected a rectangular region formed by selecting a subset of the matrix's rows and columns? Here is how to get it:

# %%
arr[[1, 5, 7, 2]][:, [0, 3, 1, 2]]

# %% [markdown]
# ### Transposing Arrays and Swapping Axes
#
# `.T` swaps the rows and the columns: shape `(2, 3)` becomes `(3, 2)`. The item at `[i, j]` moves to `[j, i]`.

# %%
mat2x3 = np.arange(6).reshape((2, 3))
mat2x3
mat2x3.T
# [[0 3]
#  [1 4]
#  [2 5]]

# %% [markdown]
# For more dimensions:
# - `.transpose()` takes the new order of all the axes
# - `.swapaxes()` swaps only two axes
# - `.T` reverses all the axes

# %%
arr234 = np.zeros((2, 3, 4))
arr234.transpose((1, 0, 2)).shape # (3, 2, 4)
arr234.swapaxes(1, 2).shape # (2, 4, 3)
arr234.T.shape # (4, 3, 2)

# %% [markdown]
# All three return views. No data is copied, so a change in the view changes the original.

# %%
mat2x3_t = mat2x3.T
mat2x3_t[0, 1] = 99
mat2x3 # mat2x3[1, 0] is now 99

# %% [markdown]
# ## Pseudorandom Number Generation
#
# You can use the `numpy.random` module for generating whole arrays of sample values from many kinds of probability distributions.

# %%
samples =np.random.standard_normal(size=(4, 4))
samples

# %% [markdown]
# `numpy.random` is an order of magnitude faster than the built-in `random` module for large samples.

# %%
from random import normalvariate
N = 1000000
%timeit samples = [normalvariate(0, 1) for _ in range(N)]
%timeit np.random.standard_normal(N)

# %% [markdown]
# These aren't truly random. They are pseudorandom. It uses a random number generator that determines deterministically what values are created.
#
# You can use a random number generator explicitly (the one before used an implicit one in its implementation).

# %%
rng = np.random.default_rng(seed=12345)
data = rng.standard_normal((2, 3))
data

type(rng)
np.random._generator.Generator

# %% [markdown]
# ## Universal Functions: Fast Element-Wise Array Functions

# %%
arr = np.arange(10)
np.sqrt(arr)
np.exp(arr)

x=rng.standard_normal(8)
y=rng.standard_normal(8)
x
y
np.maximum(x, y) # Compute the element-wise maximum in x and y

# %% [markdown]
# `np.modf`, for each element, returns the fractional and integral parts of a floating-point array (so two arrays).

# %%
remainder, whole_part = np.modf(x)
x
remainder
whole_part

# %% [markdown]
# ## Array-Oriented Programming with Arrays
#
# This is the alternative to writing loops. You express data processing tasks right away. This way of expressing them by their array instead of loops is called *vectorization*.

# %%
points = np.arange(-5, 5, 0.01)
xs, ys = np.meshgrid(points, points) # Takes two one-dimensional arrays and produces two two-dimensiosal matrices corresponding to all apirs of (x, y) in the two arrays

# %% [markdown]
# If we wish to find the magnitude of the points, you can write it as simply as:

# %%
d = np.sqrt(xs ** 2 + ys ** 2)

# %% [markdown]
# ### Broadcasting
#
# (From Appendix A of the book.)
#
# Broadcasting is how NumPy does operations on arrays with different shapes. The rule:
# 1. Compare the shapes from the right.
# 2. Each pair of sizes must be equal, or one of them must be 1.
# 3. If one shape is shorter, its missing sizes on the left count as 1.
#
# The array with size 1 acts as if it repeats along that axis.

# %%
table = np.array([[1., 1., 2.], [2., 3., 5.]]) # shape (2, 3)
table + np.array([10, 20, 30]) # (2, 3) and (3,): 3 matches 3, works
# [[11 21 32]
#  [12 23 35]]

# table + np.array([10, 20])
# (2, 3) and (2,): 3 doesn't match 2 -> ValueError

# %% [markdown]
# Example: divide each row by its sum, so that every row sums to 1.
#
# `table.sum(axis=1)` has shape `(2,)`, so it fails like above. `keepdims=True` keeps the axis with size 1: shape `(2, 1)`, which works.
#
# Careful: with a square table, you get no error without `keepdims`, but the result is wrong.

# %%
row_sums = table.sum(axis=1, keepdims=True)
row_sums.shape # (2, 1)
table / row_sums
# [[0.25 0.25 0.5 ]
#  [0.2  0.3  0.5 ]]

# %% [markdown]
# ### Expressing Conditional Logic as Array Operations
#
# You can do other logic like:

# %%
xarr = np.array([1.1, 1.2, 1.3, 1.4, 1.5])
yarr = np.array([2.1, 2.2, 2.3, 2.4, 2.5])
cond = np.array([True, False, True, True, False])

result = [(x if c else y) for x, y, c in zip(xarr, yarr, cond)]

# %% [markdown]
# Problems with this: this is interpreted Python code, so it won't be fast. Use `np.where` instead.

# %%
result = np.where(cond, xarr, yarr)

# %% [markdown]
# You can also use *scalars* like this.
#
# An example of replacing all positive values with 2 and all negative values with -2:

# %%
arr = rng.standard_normal((4, 4))
arr

np.where(arr > 0, 2, -2)

# %% [markdown]
# ### Mathematical and Statistical Methods

# %%
arr=rng.standard_normal((5, 4))
arr

arr.mean()
np.mean(arr)
arr.sum()

# %% [markdown]
# Functions like `mean` and `sum` take an optional `axis` argument that computes the statistic over the given axis, resulting in an array with one less dimension.
#
# It's equal to removing that axis right away:
# - If you have an array of shape `(2, 3)`, `axis=0` removes the `2`, leaving shape `(3,)`
# - If you have an array of shape `(2, 3)`, `axis=1` removes the `3`, leaving shape `(2,)`

# %%
arr.mean(axis=1) # -> Compute mean across the columns
arr.sum(axis=0) # -> Compute sum down the rows

# %% [markdown]
# More formally, **Axis k is the k-th index of the array. Applying op along axis k means: hold all the other indices fixed, let index k run over all its values, and apply op to the numbers you get.**

# %% [markdown]
# Other statistics work the same way, with or without `axis`:
# - `std`, `var` -> standard deviation and variance
# - `min`, `max` -> the smallest and largest values
# - `argmin`, `argmax` -> the **index** of the smallest and largest values, not the values

# %%
scores = np.array([[3., 9., 6.], [8., 2., 5.]])
scores.std()
scores.var(axis=0) # [6.25 12.25 0.25]
scores.min() # 2.0
scores.max(axis=1) # [9. 8.]
scores.argmin() # 4, without axis it's the index in the flattened array
scores.argmax(axis=1) # [1 0], the column index of the max in each row

# %% [markdown]
# Functions like `cumsum` and `cumprod` produce an array of intermediate results.

# %%
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7])
arr.cumsum() # prefix sum

arr = np.array([[1, 2, 3],
                [4, 5, 6]])

arr.cumsum(axis=0)   # going down each column
# [[1 2 3]
#  [5 7 9]]          1+4, 2+5, 3+6

arr.cumsum(axis=1)   # going along each row
# [[ 1  3  6]        1, 1+2, 1+2+3
#  [ 4  9 15]]       4, 4+5, 4+5+6

# %% [markdown]
# ### Methods for Boolean Arrays
#
# `True` is coerced to 1 and `False` to 0. So the `.sum()` method calculates the no. of `True` values (here, the no. of positive values).

# %%
arr=rng.standard_normal(100)
(arr > 0).sum()


# %% [markdown]
# Use `.any` and `.all` to check them too.

# %%
(arr > 0).any()
(arr > 0).all()

# %% [markdown]
# ### Sorting
#
# You can do sorting in place using `.sort`.

# %%
arr = rng.standard_normal(6)
arr
arr.sort()
arr

# %% [markdown]
# You can sort the values across an axis:
# - `arr.sort(axis=0)` sorts the values within each column
# - `arr.sort(axis=1)` sorts the values across each row

# %%
arr = rng.standard_normal((5, 3))
arr

arr.sort(axis=0)
arr

arr.sort(axis=1)
arr


# %% [markdown]
# The high-level `numpy.sort()` function doesn't sort in place. It creates a new one.

# %% [markdown]
# ### Unique and Other Set Logic
#
# `numpy.unique` returns the sorted unique values in an array.
#
# The pure Python alternative is `sorted(set(names))`.

# %%
names = np.array(["Bob", "Will", "Joe", "Bob", "Will", "Joe", "Joe"])
np.unique(names)

# %% [markdown]
# You can use `np.isin` to test membership of the values in another, returning a boolean array.

# %%
values = np.array([6, 0, 0, 3, 2, 5, 6])
np.isin(values, [2, 3, 6])

# %% [markdown]
# ## File Input and Output with Arrays
#
# You can save and load data to and from disk using NumPy's built-in binary format.

# %%
arr=np.arange(10)
np.save("some_array", arr)

# %% [markdown]
# Load it now:

# %%
np.load("some_array.npy")

# %% [markdown]
# You can use `savez` to save **multiple** arrays in an uncompressed archive.

# %%
np.savez("array_archive.npz", a=arr, b=arr)

# %% [markdown]
# Load them using the names u gave these arrays:

# %%
np.load("array_archive.npz")["a"]

# %% [markdown]
# ## Linear Algebra

# %%
x = np.array([[1., 2., 3.], [4., 5., 6.]])
y = np.array([[6., 23.], [-1, 7], [8, 9]])

x.dot(y) # Or np.dot(x, y)

# %% [markdown]
# Note: This is used for dot products. For 2D arrays, it does it for every row and every column. YEP, that is matrix multiplication.
#
# You can do matrix multiplication using `@` too.

# %%
x @ np.ones(3)

# %% [markdown]
# Don't mix up `*` and `@`: `*` multiplies item by item, `@` is matrix multiplication.

# %%
m1 = np.array([[1, 2], [3, 4]])
m2 = np.array([[10, 0], [0, 10]])
m1 * m2
# [[10  0]
#  [ 0 40]]

m1 @ m2
# [[10 20]
#  [30 40]]

# %% [markdown]
# `np.linalg` has a standard set of functions too.

# %%
from numpy.linalg import inv, qr

X = rng.standard_normal((5, 5))

mat = X.T @ X

inv(mat)

mat @ inv(mat)

# %% [markdown]
# ## Example: Random Walks

# %%
import random
position = 0
walk = [position]
nsteps = 1000
for _ in range(nsteps):
  step = 1 if random.randint(0, 1) else -1
  position += step
  walk.append(position)


# %% [markdown]
# In NumPy, this would be:

# %%
nsteps = 1000
rng=np.random.default_rng(seed=42)
draws = rng.integers(0, 2, size=nsteps)
steps = np.where(draws == 0, 1, -1)
walk = steps.cumsum()

# %% [markdown]
# And also do some stats:

# %%
walk.min()
walk.max()
