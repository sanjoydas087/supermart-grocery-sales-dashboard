# supermart-grocery-sales-dashboard
# Amazon India Sales Dashboard
**Student:** Sanjoy Das  |  **Tool used:** [Python (Streamlit, Pandas, Plotly, scikit-learn)]
## 1. Project overview
[SapphireIQ asked for a dashboard that shows how a grocery retailer is performing on sales, products, profit and discounts, and geography. This project turns the Supermart Grocery Sales file into an interactive Streamlit dashboard for the management team, with a short insight and a suggested action beside every chart]
## 2. Dataset 
[ 9,994 rows and 11 columns (Order ID, Customer Name, Category, Sub Category, City, Order Date, Region, Sales, Discount, Profit, State).
- **Date range:** 3 Jan 2015 to 30 Dec 2018.
- **Coverage:** 7 categories, 23 sub-categories, 24 cities, 5 regions and one state (Tamil Nadu).]
## 3. Data preparation- 
-Checks done: [0 missing values, 0 duplicate rows, 9,994 unique Order IDs (one line per order), correct data types for Sales, Discount and Profit.]
- Fields I created: [Month-Year, Year, Weekday, Discount band, Profit margin % per transaction.]
## 4. KPI definitions
- Total Sales = [ sum of Sales .]
- Profit Margin % = [Total Profit ÷ Total Sales × 100.]
- Average Order Value = Total Sales ÷ number of unique Order IDs.
- Average Discount = mean of Discount (stored as a fraction, 0.20 = 20%).
- Year-on-year growth = latest year versus the previous year using the same calendar months, so
a partial year is never compared with a full one
## 5. Dashboard preview
![Dashboard](screenshots/dashboard.png)
## 6. Key findings
1. [Total sales are ₹1.50 crore and total profit is ₹37.47 lakh, a 25.1% profit margin.]
2. [Sales grew every year: ₹29.8 lakh in 2015 to ₹49.8 lakh in 2018. Growth was +5.3% in 2016,
+23.6% in 2017 and +28.6% in 2018.]
3. [The seven categories are almost equal in size. Eggs, Meat & Fish leads with 15.2% of sales and
Oil & Masala is lowest with 13.6%, so no single category carries the business.]
## 7. Recommendations
1. [Review the Oil & Masala price and cost structure, because it has the lowest margin of all
categories while sales are close to the average category]
2. [Do not use discount depth as a profit lever. Discount does not move profit in this data, so test
targeted offers against order value instead.]
## 8. How to use the dashboard
[
- Sidebar filters: order date range, Category, Region and City. Every KPI, chart, insight and
number changes with them
- Display settings: Top N for ranked charts, forecast horizon in months, and minimum rows per
segment for the Explorer
- Tabs: Summary, Sales, Products, Profit, Geography, Customers, Explorer, Predictive, Report
and Data Quality.
- Objective panels: tabs 1 to 4 start with the brief's questions and answer each task with live
numbers, with buttons that open the chart behind the answer
- Chart gallery: each tab has numbered cards that open one chart in a larger view, with Previous
and Next buttons.
- Report: downloads a PDF summary for management.
]
## 9. Limitations
[
- No cost, inventory, stock-out, budget, target or cash-flow data, so profit cannot be checked
against a definition and conclusions stay at sales and recorded-profit level.
- No product names, return or cancellation status, so product analysis stops at sub-category and
return rate cannot be measured.
- Only one state (Tamil Nadu), so a state comparison is not possible. City differences are mostly
small
]
