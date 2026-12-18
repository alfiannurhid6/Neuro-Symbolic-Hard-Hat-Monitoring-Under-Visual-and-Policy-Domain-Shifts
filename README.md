Donwload the dataset and model weight.

https://drive.google.com/drive/folders/193u65DiZ2wvvBj9v3U_f0FWYFBbRGcrC?usp=sharing
Put it in the same folder together with the code. 

1. dataset_synthetic.py

   To synthesize the domain covariate shift dataset under different condition. 
2. EDA.py

   Use to see the domain distribution on synthesized data different using T-sne Visualization
3. Evaluation.py

   Run to do Object detection task on different domain shift.
4. Evaluation_rule.py

   To run the Rule auditing and classify high-level scence label Safety_violation(). 
5. Light_weight_adap.py

   Applying light domain adaptation by finding optimal thershold parameter defined by the user, also display the MMD distance and change of performance of the new therholding rule.
6. Evaluation_rule_on_shift.py

   To evaluate rule auditing on Rulfe shift where every area should wear helmet. 


7. Comparison.py
   
   Additional to plot the Metrics Score before and after adaptation. 
  
