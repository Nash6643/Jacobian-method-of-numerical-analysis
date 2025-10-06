/**
 * JacobiSolver.java
 * * Implements the Jacobi Iterative Method to numerically solve a system of linear
 * equations A*x = b. This method is preferred for large, sparse, and diagonally 
 * dominant matrices, often encountered when solving Partial Differential Equations (PDEs).
 */
public class JacobiSolver {

    // --- Core Jacobi Method Implementation ---
    /**
     * Solves the system of linear equations A*x = b using the Jacobi iterative method.
     * * @param A The coefficient matrix (must be square and preferably strictly diagonally dominant).
     * @param b The right-hand side vector.
     * @param maxIterations The maximum number of iterations to perform.
     * @param tolerance The desired convergence threshold.
     * @return The approximate solution vector x.
     */
    public static double[] jacobiSolve(double[][] A, double[] b, int maxIterations, double tolerance) {
        int n = b.length;
        
        // 1. Initialize the solution vectors
        // x_k: Current iteration's solution vector (x^{(k)})
        double[] x_k = new double[n]; 
        // x_k_plus_1: Next iteration's solution vector (x^{(k+1)})
        double[] x_k_plus_1 = new double[n]; 
        
        double error = Double.MAX_VALUE;
        int k = 0; // Iteration counter

        System.out.println("Starting Jacobi Iteration...");

        // Iteration Loop
        while (k < maxIterations && error > tolerance) {
            // Calculate the next approximation x_k_plus_1
            for (int i = 0; i < n; i++) {
                
                // The iterative formula is:
                // x_i^(k+1) = (1/a_ii) * ( b_i - SUM_{j!=i} (a_ij * x_j^(k)) )
                
                double sum = 0.0;
                // Summation term (off-diagonal elements)
                for (int j = 0; j < n; j++) {
                    if (i != j) {
                        sum += A[i][j] * x_k[j];
                    }
                }
                
                // Check for zero on the diagonal (necessary for division)
                if (A[i][i] == 0.0) {
                    System.err.println("Error: Matrix is not diagonally invertible (zero on diagonal at index " + i + ")");
                    return x_k;
                }

                // Compute the new value for x_i
                x_k_plus_1[i] = (b[i] - sum) / A[i][i];
            }

            // 2. Calculate Convergence Error (using the L2 norm, or Euclidean distance)
            error = 0.0;
            for (int i = 0; i < n; i++) {
                error += Math.pow(x_k_plus_1[i] - x_k[i], 2);
            }
            error = Math.sqrt(error);

            // 3. Update the solution vector for the next iteration
            // Copy x_k_plus_1 values back to x_k (simultaneous update characteristic of Jacobi)
            System.arraycopy(x_k_plus_1, 0, x_k, 0, n);
            
            // Optional: Print iteration status
            if (k % 5 == 0 || k == maxIterations - 1) {
                System.out.printf("Iteration %d | Error: %.6f\n", k, error);
            }
            
            k++;
        }
        
        System.out.printf("Convergence reached after %d iterations (Final Error: %.6f)\n", k, error);
        return x_k;
    }

    // --- Main Method for Demonstration ---
    public static void main(String[] args) {
        
        // Example System: A*x = b
        // 20x + 1y - 2z = 17
        // 3x + 20y - 1z = -18
        // 2x - 3y + 20z = 25
        // (The exact solution is x=1, y=-1, z=1)

        // Coefficient Matrix A (Diagonally Dominant)
        double[][] A = {
            {20.0, 1.0, -2.0},
            {3.0, 20.0, -1.0},
            {2.0, -3.0, 20.0}
        };

        // Right-hand side vector b
        double[] b = {17.0, -18.0, 25.0};
        
        // Numerical parameters
        int maxIterations = 50;
        double tolerance = 1e-6; // 0.000001
        
        // Solve the system
        double[] solution = jacobiSolve(A, b, maxIterations, tolerance);

        // Print Results
        System.out.println("\n--- Final Results ---");
        System.out.printf("Approximate solution x: [x=%.4f, y=%.4f, z=%.4f]\n", 
                          solution[0], solution[1], solution[2]);
        System.out.println("Expected (Exact) solution: [x=1.0, y=-1.0, z=1.0]");
    }
}
