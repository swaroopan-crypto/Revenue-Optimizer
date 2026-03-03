import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze(filename='online_retail.csv'):
    if not os.path.exists(filename):
        print(f"Error: {filename} not found.")
        return
    
    print("Loading data...")
    df = pd.read_csv(filename)
    
    # 1. Cleaning Checklist
    print("Cleaning data...")
    df = df.dropna(subset=['Description', 'Quantity', 'UnitPrice'])
    df = df[df['Quantity'] > 0]
    df = df[(df['UnitPrice'] > 0.5) & (df['UnitPrice'] < 1000)]
    df = df[df['Quantity'] < 1000]
    
    if 'InvoiceDate' in df.columns:
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    df['Revenue'] = df['Quantity'] * df['UnitPrice']
    
    # 2. Price Variation Analysis
    price_variations = df.groupby('StockCode')['UnitPrice'].nunique()
    products_with_variation = price_variations[price_variations >= 3].index
    analysis_df = df[df['StockCode'].isin(products_with_variation)]
    
    product_price_qty = analysis_df.groupby(['StockCode', 'UnitPrice'])['Quantity'].sum().reset_index()
    
    results = []
    
    # 3. Calculate Price Elasticity & Revenue Optimization
    print(f"Analyzing {len(products_with_variation)} products...")
    
    for stock_code in products_with_variation:
        product_data = product_price_qty[product_price_qty['StockCode'] == stock_code].copy()
        
        # Log transformation
        product_data['log_price'] = np.log(product_data['UnitPrice'])
        product_data['log_quantity'] = np.log(product_data['Quantity'] + 1) # +1 to avoid log(0) if any

        
        # Linear Regression
        X = product_data[['log_price']]
        y = product_data['log_quantity']
        
        model = LinearRegression()
        model.fit(X, y)
        
        elasticity = model.coef_[0]
        r_squared = model.score(X, y)
        
        # Revenue Optimization for products with negative elasticity
        current_price = product_data['UnitPrice'].iloc[0] # taking an arbitrary sample price or average
        current_quantity = product_data['Quantity'].iloc[0]
        
        optimal_price = current_price
        optimal_revenue = current_price * current_quantity
        revenue_increase_pct = 0.0
        
        if elasticity < 0.0:
            def revenue_function(price):
                quantity = current_quantity * (price / current_price) ** elasticity
                revenue = price * quantity
                return -revenue
            
            # Find optimal price within a reasonable range (0.5 to 5.0 of current price might be too wide, say 50% to 200%)
            min_price = max(0.5, current_price * 0.5)
            max_price = current_price * 2.0
            
            res = minimize_scalar(revenue_function, bounds=(min_price, max_price), method='bounded')
            optimal_price = res.x
            optimal_quantity = current_quantity * (optimal_price / current_price) ** elasticity
            optimal_revenue = optimal_price * optimal_quantity
            
            current_revenue = current_price * current_quantity
            if current_revenue > 0:
                revenue_increase_pct = ((optimal_revenue / current_revenue) - 1) * 100
                
        results.append({
            'StockCode': stock_code,
            'PriceElasticity': elasticity,
            'R_Squared': r_squared,
            'CurrentPrice': current_price,
            'CurrentRevenue': current_price * current_quantity,
            'OptimalPrice': optimal_price,
            'OptimalRevenue': optimal_revenue,
            'RevenueIncreasePct': revenue_increase_pct
        })
        
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by='RevenueIncreasePct', ascending=False)
    
    # Generate CSV Output
    results_df.to_csv('results_summary.csv', index=False)
    print("Optimization complete. Saved to 'results_summary.csv'.")
    
    # 4. Generate Visualization for the top product
    if len(results_df) > 0:
        top_product = results_df.iloc[0]['StockCode']
        top_data = product_price_qty[product_price_qty['StockCode'] == top_product]
        
        # Recalculate model for this top product to plot
        X = np.log(top_data[['UnitPrice']])
        y = np.log(top_data['Quantity'] + 1)
        model = LinearRegression()
        model.fit(X, y)
        
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=top_data, x='UnitPrice', y='Quantity', s=100)
        
        # Predict values to plot line
        price_range = np.linspace(top_data['UnitPrice'].min(), top_data['UnitPrice'].max(), 100).reshape(-1, 1)
        # Create a DataFrame with the same feature name 'UnitPrice' to avoid warning
        X_pred = pd.DataFrame(np.log(price_range), columns=['UnitPrice'])
        predicted_log_qty = model.predict(X_pred)
        predicted_qty = np.exp(predicted_log_qty) - 1
        
        plt.plot(price_range, predicted_qty, color='red', linewidth=2)
        top_elasticity = results_df.iloc[0]['PriceElasticity']
        plt.title(f'Price-Demand for {top_product} (Elasticity: {top_elasticity:.2f})')
        plt.xlabel('Unit Price ($)')
        plt.ylabel('Quantity Sold')
        plt.savefig('price_elasticity_plot.png', dpi=300, bbox_inches='tight')
        print(f"Saved visualization for top product {top_product} to 'price_elasticity_plot.png'")
        
        print("\nTop 5 Products with Highest Revenue Potential:")
        for idx, row in results_df.head(5).iterrows():
            print(f"- {row['StockCode']}: Current ${row['CurrentPrice']:.2f} -> Optimal ${row['OptimalPrice']:.2f} (+{row['RevenueIncreasePct']:.1f}% / +${(row['OptimalRevenue'] - row['CurrentRevenue']):.2f})")

if __name__ == '__main__':
    analyze()
