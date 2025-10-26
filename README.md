# LTV Prediction Demo
## Files:
- ltv_predictions.csv: Predictions and segments by customer
- rf_ltv_model.pkl: Trained Random Forest model
- feature_importance.png: Feature importance plot
- actual_vs_pred.png: Prediction error plot
- This README

## Example Features:
   customer_id  freq         aov  recency_days  lifetime_days  predicted_ltv  \
0            1     9  121.992222           195            771    1177.438688   
1            2     6   93.243333           125            650     487.608814   
2            3     4  132.707500            99            670     568.479127   
3            4     2  176.240000           580            243     370.845773   
4            5     5  160.742000            31            947     836.088578   

    segment  
0  Platinum  
1      Gold  
2      Gold  
3    Silver  
4  Platinum  

Model MAE: 92.10
RMSE: 112.57

---
Generated synthetic data for illustration. Replace `transactions` dataframe with your real data.