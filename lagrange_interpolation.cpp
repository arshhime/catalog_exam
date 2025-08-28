// poly_interpolate.cpp
// Compile: g++ -std=c++17 poly_interpolate.cpp -o poly_interpolate
// Requires nlohmann::json single-header (https://github.com/nlohmann/json).
// Put json.hpp in the same directory or installed include path.

#include <bits/stdc++.h>
#include "json (1).hpp" // nlohmann::json

using json = nlohmann::json;
using ld = long double;

static long long parseBaseToInteger(const std::string &digits, int base) {
    // parse as integer (fits into long long for typical testcases)
    long long value = 0;
    for (char ch : digits) {
        int digit;
        if ('0' <= ch && ch <= '9') digit = ch - '0';
        else if ('A' <= ch && ch <= 'Z') digit = ch - 'A' + 10;
        else if ('a' <= ch && ch <= 'z') digit = ch - 'a' + 10;
        else digit = 0;
        value = value * base + digit;
        // NOTE: no overflow checking here; for huge values use big-int libs.
    }
    return value;
}

// Gaussian elimination on an n x n matrix to solve A * coeffs = b
// All arithmetic in long double
std::vector<ld> solveLinearSystem(std::vector<std::vector<ld>> A, std::vector<ld> b) {
    int n = (int)A.size();
    for (int i = 0; i < n; ++i) {
        A[i].push_back(b[i]);
    }
    // forward elimination
    for (int col = 0, row = 0; col < n && row < n; ++col, ++row) {
        // find pivot
        int sel = row;
        for (int i = row; i < n; ++i)
            if (fabsl(A[i][col]) > fabsl(A[sel][col])) sel = i;
        if (fabsl(A[sel][col]) < 1e-18) {
            // singular or nearly singular - continue
            --row;
            continue;
        }
        std::swap(A[sel], A[row]);
        // normalize pivot row
        ld pivot = A[row][col];
        for (int j = col; j <= n; ++j) A[row][j] /= pivot;
        // eliminate others
        for (int i = 0; i < n; ++i) if (i != row) {
            ld factor = A[i][col];
            for (int j = col; j <= n; ++j) A[i][j] -= factor * A[row][j];
        }
    }
    // Read solution
    std::vector<ld> x(n, 0);
    for (int i = 0; i < n; ++i) x[i] = A[i][n];
    return x;
}

int main(int argc, char** argv) {
    std::string filename = "input.json";
    if (argc >= 2) filename = argv[1];

    std::ifstream ifs(filename);
    if (!ifs.is_open()) {
        std::cerr << "Could not open " << filename << "\n";
        return 1;
    }

    json j;
    try {
        ifs >> j;
    } catch (std::exception &e) {
        std::cerr << "Failed to parse JSON: " << e.what() << "\n";
        return 1;
    }

    if (!j.contains("keys") || !j["keys"].contains("k")) {
        std::cerr << "JSON must contain keys.k\n";
        return 1;
    }

    int k = j["keys"]["k"].get<int>();
    // collect all (x,y) pairs from JSON (skip "keys")
    std::vector<std::pair<long long,long long>> pts;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "keys") continue;
        // key is x
        long long x;
        try {
            x = std::stoll(it.key());
        } catch (...) {
            continue;
        }
        if (!it.value().is_object()) continue;
        if (!it.value().contains("base") || !it.value().contains("value")) continue;
        std::string base_s = it.value()["base"].get<std::string>();
        std::string val_s = it.value()["value"].get<std::string>();
        int base = std::stoi(base_s);
        long long y = parseBaseToInteger(val_s, base);
        pts.push_back({x,y});
    }

    if ((int)pts.size() < k) {
        std::cerr << "Not enough points found: found " << pts.size() << " need " << k << "\n";
        return 1;
    }

    // Sort by x to pick deterministic first k points (smallest x)
    std::sort(pts.begin(), pts.end(), [](auto &a, auto &b){ return a.first < b.first; });
    pts.resize(k);

    // Build Vandermonde matrix for degree m = k-1.
    // We solve for coefficients: a0 + a1*x + a2*x^2 + ... = y
    int n = k;
    std::vector<std::vector<ld>> A(n, std::vector<ld>(n, 0));
    std::vector<ld> bvec(n, 0);
    for (int i = 0; i < n; ++i) {
        long long x = pts[i].first;
        long long y = pts[i].second;
        ld xp = 1;
        for (int j = 0; j < n; ++j) {
            A[i][j] = xp; // x^j
            xp *= (ld)x;
        }
        bvec[i] = (ld)y;
    }

    std::vector<ld> coeffs = solveLinearSystem(A, bvec);

    // Output coefficients (a0..a_{m}) and secret c assumed to be a0
    std::cout.setf(std::ios::fixed);
    std::cout << std::setprecision(6);
    std::cout << "Using points (x,y):\n";
    for (auto &p : pts) std::cout << "(" << p.first << ", " << p.second << ")\n";
    std::cout << "\nPolynomial coefficients (a0 + a1*x + a2*x^2 + ...):\n";
    for (size_t i = 0; i < coeffs.size(); ++i) {
        std::cout << "a" << i << " = " << (double)coeffs[i] << "\n";
    }
    // secret c = constant term
    ld secret_c = coeffs.size() ? coeffs[0] : 0;
    // If it's very close to an integer, print integer
    long long maybeInt = llround(secret_c);
    if (fabsl(secret_c - (ld)maybeInt) < 1e-6) {
        std::cout << "\nSecret c (constant term) = " << maybeInt << "\n";
    } else {
        std::cout << "\nSecret c (constant term) = " << (double)secret_c << "\n";
    }

    return 0;
}
