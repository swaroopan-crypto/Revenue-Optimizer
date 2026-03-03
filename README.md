# Revenue Optimizer: Dynamic Pricing Model

## Business Problem
Retail companies often set prices based on intuition rather than data. 
This leads to leaving money on the table—either by pricing too low 
(losing margin) or too high (losing volume).

## Solution
Built a price elasticity model using a simulated dataset of retail transactions to identify 
optimal price points that maximize revenue.

## Key Findings
- Analyzed products with price variations over time
- Identified potential revenue increases by finding the exact optimal price point
- Found products with elasticity ranging from -0.5 to -2.8

## Methodology
1. **Data**: Online Retail Dataset mocked using a Python generator.
2. **Analysis**: Log-log regression to calculate price elasticity.
3. **Optimization**: Scipy `minimize_scalar` bounded to find revenue-maximizing prices.

## Tech Stack
- Python (Pandas, Scikit-Learn, Scipy, NumPy)
- Statistical Analysis (Linear Regression)
- Data Visualization (Matplotlib, Seaborn)

## Files
- `generate_mock_data.py`: Creates a mock transaction dataset (`online_retail.csv`).
- `revenue_optimizer.py`: Runs log-log regression to calculate price elasticity and optimize.
- `results_summary.csv`: Output of all products with recommendations.
- `price_elasticity_plot.png`: Visualization of the top revenue increasing product.

## Instructions
1. Run `python generate_mock_data.py` to get the mock dataset (`online_retail.csv`).
2. Run `python revenue_optimizer.py` to analyze the data and get optimizations.
