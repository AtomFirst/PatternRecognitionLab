import numpy as np
import matplotlib.pyplot as plt


def distance(x,y):
    return np.linalg.norm(x-y,2)


class KNN:
    def __init__(self,k:int):
        self.k=k

    def fit(self,train):
        self.train=train

    def get_nearest_k_labels(self,x):
        dis2label=[]
        for label,features in self.train.items():
            for feature in features:
                dis2label.append((distance(x,np.array(feature)),label))
        dis2label.sort(key=lambda x:x[0])
        # print(f'!debug {dis2label=}')
        return [x[1] for x in dis2label[:self.k]]

    def predict(self,x):
        nearest_k_labels=self.get_nearest_k_labels(x)
        cnt={}
        for label in nearest_k_labels:
            cnt[label]=cnt.get(label,0)+1
        return max(cnt,key=cnt.get)


train_dataset={
    'black':[
        [1,2],
        [2,3],
        [3,1],
    ],
    'red':[
        [6,5],
        [7,7],
        [8,6],
    ],
}


def show():
    pass


def main():
    knn=KNN(1)
    knn.fit(train_dataset)
    while True:
        x=list(map(int,input('input x1 x2: ').split()))
        x=np.array(x)

        print(f'{knn.predict(x)=}')


if __name__=='__main__':
    main()