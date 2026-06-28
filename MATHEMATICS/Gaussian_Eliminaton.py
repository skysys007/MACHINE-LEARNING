import numpy as np


def swap_rows(M, row_index_1, row_index_2):
    M = M.copy()
    M[[row_index_1, row_index_2]] = M[[row_index_2, row_index_1]]
    return M


def get_index_first_non_zero_value_from_column(M, column, starting_row):
    column_array = M[starting_row:, column]

    for i, val in enumerate(column_array):
        if not np.isclose(val, 0, atol=1e-5):
            return i + starting_row

    return -1


def get_index_first_non_zero_value_from_row(M, row, augmented=False):
    M = M.copy()

    if augmented:
        M = M[:, :-1]

    row_array = M[row]

    for i, val in enumerate(row_array):
        if not np.isclose(val, 0, atol=1e-5):
            return i

    return -1


def augmented_matrix(A, B):
    return np.hstack((A, B))


def row_echelon_form(A, B):
    det_A = np.linalg.det(A)

    if np.isclose(det_A, 0):
        return "Singular system"

    A = A.copy().astype("float64")
    B = B.copy().astype("float64")

    M = augmented_matrix(A, B)
    num_rows = len(A)

    for row in range(num_rows):
        pivot_candidate = M[row, row]

        if np.isclose(pivot_candidate, 0):
            first_non_zero = get_index_first_non_zero_value_from_column(M, row, row)
            M = swap_rows(M, row, first_non_zero)
            pivot = M[row, row]
        else:
            pivot = pivot_candidate

        M[row] /= pivot

        for j in range(row + 1, num_rows):
            M[j] -= M[j, row] * M[row]

    return M


def back_substitution(M):
    M = M.copy()
    num_rows = M.shape[0]

    for row in reversed(range(num_rows)):
        substitution_row = M[row]
        index = get_index_first_non_zero_value_from_row(M, row, augmented=True)

        for j in range(row):
            M[j] -= M[j, index] * substitution_row

    return M[:, -1]


def gaussian_elimination(A, B):
    row_echelon_M = row_echelon_form(A, B)

    if isinstance(row_echelon_M, str):
        return row_echelon_M

    return back_substitution(row_echelon_M)


# Sample matrix
A = np.array([
    [2, 1, -1],
    [-3, -1, 2],
    [-2, 1, 2]
])

B = np.array([
    [8],
    [-11],
    [-3]
])

solution = gaussian_elimination(A, B)
print(solution)
