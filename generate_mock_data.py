import pandas as pd
import numpy as np

def generate_data(filename='online_retail.csv'):
    np.random.seed(42)
    # Generate 10,000 completely mock transactions
    n_transactions = 10000
    
    # Generate 50 unique products
    stock_codes = [f'PROD_{i:03d}' for i in range(1, 51)]
    descriptions = [f'Product {i}' for i in range(1, 51)]
    
    # We want price variations for elasticity to work. Let's create a base price for each product.
    base_prices = np.random.uniform(5.0, 50.0, 50)
    
    data = []
    
    for _ in range(n_transactions):
        # Pick a product
        prod_idx = np.random.randint(0, 50)
        stock_code = stock_codes[prod_idx]
        description = descriptions[prod_idx]
        base_price = base_prices[prod_idx]
        
        # Introduce price variations: base price +/- 20%
        variation = np.random.uniform(-0.2, 0.2)
        unit_price = round(base_price * (1 + variation), 2)
        
        # Quantity depends on price (simulating elasticity)
        # Elasticity: if price goes up, quantity goes down.
        # Let's assign an elasticity randomly between -0.5 and -2.5 for each product
        elasticity_factor = base_price % 2.0 - 2.5 # pseudorandom elasticity for this product
        
        # Base quantity
        base_qty = np.random.randint(50, 200)
        
        # Expected quantity based on price variation
        # Q = Q0 * (P/P0)^E
        quantity = int(base_qty * ((unit_price / base_price) ** elasticity_factor))
        
        # Add some noise
        quantity = max(1, quantity + np.random.randint(-5, 5))
        
        # Random date
        date = pd.Timestamp('2024-01-01') + pd.to_timedelta(np.random.randint(0, 365), unit='D')
        
        data.append({
            'InvoiceNo': f'INV{np.random.randint(100000, 999999)}',
            'StockCode': stock_code,
            'Description': description,
            'Quantity': quantity,
            'InvoiceDate': date,
            'UnitPrice': unit_price,
            'CustomerID': f'CUST{np.random.randint(1000, 9999)}',
            'Country': 'United Kingdom'
        })
        
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"Generated {filename} with {n_transactions} mock transactions.")

if __name__ == '__main__':
    generate_data()
