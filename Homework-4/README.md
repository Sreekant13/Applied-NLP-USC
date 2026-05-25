### For this assignment, I am submitting both extension files(.ipynb and .py)
#### We need to extract the zip file in a folder and run either the ipynb file extention or the py file extention(named: Baheti_Sreekant_HW4)
### For my code, I have used python version 3.12.5

### For running .py extension:
### Keep all the datasets(namely "train", "test", "dev" and "glove.6B.100d.txt" files) in a folder named "data" and this folder "data" should be in the same folder where my python file "Baheti_Sreekant_HW4.py" is extracted
### Open the terminal to that location 
### Run the command(without double inverted commas("")): "python ./Baheti_Sreekant_HW4.py" or "python .\Baheti_Sreekant_HW4.py"
### Will get the output accordingly

#### For running .ipynb extension:
#### Keep all the datasets(namely "train", "test", "dev" and "glove.6B.100d.txt" files) in a folder named "data" and this folder "data" should be in the same folder where my python file "Baheti_Sreekant_HW4.ipynb" is extracted
#### Use the feature "Run All" in VS Code with Jupyter Extension or a Jupyter Notebook to run all the code cells

On that note, after running of the python file or notebook, it will generate the following files:
1. blstm1.pt
2. blstm2.pt
3. dev1.out
4. dev2.out
5. test1.out
6. test2.out

It will also print the following details:
1. Using device
2. Vocabulary Size
3. Number of NER Tags
4. Checking train_loader contents (1 Batch)
5. Checking dev_loader contents (1 Batch)
6. Checking test_loader contents (1 Batch)
Based on Task 1:
7. Epochs for Task 1 along with Loss and Validation (including Precision, Recall and F1 Score)
Based on task 2:
8. Model details of BiLSTM_NER
9. Epochs for Task 1 along with Loss and Validation (including Precision, Recall and F1 Score)
Based on Submission Number 3:
##### 10:
##### Saved predictions to dev1.out
##### Saved predictions to dev2.out
##### Saved predictions to test1.out
##### Saved predictions to test2.out




