#include <QCoreApplication>
# include <CORE/dataset.h>
# include <CORE/parameterlist.h>
# include <TREE/randomforest.h>

Dataset *trainSet    =NULL;
Dataset *testSet     =NULL;
ParameterList mainParams;

int tree_ntrees=        100;
int tree_maxdepth=      12;
int tree_minsamples=    5;
int random_seed=        1;
int run_iters  =        30;

RandomForest *rf=NULL;

/** STATISTICS
 */

double average_test_error   = 0.0;
double average_class_error  = 0.0;
double average_precision    = 0.0;
double average_recall       = 0.0;
double average_f1score      = 0.0;

void 	printConfusionMatrix(
    vector<double> &T,vector<double> &O,
    double &avg_precision,double &avg_recall)
{
    int i,j;
    int N=T.size();
    int nclass=trainSet->getPatternClass().size();
    int **CM;
    //printf("** CONFUSION MATRIX ** Number of classes: %d\n",nclass);
    CM=new int*[nclass];
    for(i=0;i<nclass;i++) CM[i]=new int[nclass];
    for(i=0;i<nclass;i++)
        for(j=0;j<nclass;j++) CM[i][j] = 0;

    for(i=0;i<N;i++) CM[(int)T[i]][(int)O[i]]++;

    vector<double> precision;
    vector<double> recall;
    precision.resize(nclass);
    recall.resize(nclass);

    for(i=0;i<nclass;i++)
    {
        double sum = 0.0;
        for(j=0;j<nclass;j++)
            sum+=CM[j][i];

        precision[i]=sum==0?-1.0:CM[i][i]/sum;
        sum = 0.0;
        for(j=0;j<nclass;j++)
            sum+=CM[i][j];
        recall[i]=sum==0?-1.0:CM[i][i]/sum;
    }

    for(i=0;i<nclass;i++)
    {
        for(j=0;j<nclass;j++)
        {
         //   printf("%4d ",CM[i][j]);
        }
        //printf("\n");
        delete[] CM[i];
    }
    delete[] CM;
    avg_precision = 0.0;
    avg_recall = 0.0;
    int total_classes1 = nclass;
    int total_classes2 = nclass;
    for(int i=0;i<nclass;i++)
    {
        if(precision[i]<0)
            total_classes1--;
        else
            avg_precision+=precision[i];
        if(recall[i]<0)
            total_classes2--;
        else
            avg_recall+=recall[i];
    }
    avg_precision/=total_classes1;
    avg_recall/=total_classes2;
}

void makeParams()
{
    mainParams.addParam(Parameter("train_file","","The trainfile used here"));
    mainParams.addParam(Parameter("test_file","","The test file used"));
    mainParams.addParam(Parameter("tree_ntrees",100,10,1000,"Number of trees"));
    mainParams.addParam(Parameter("tree_maxdepth",12,1,100,"Max tree depth"));
    mainParams.addParam(Parameter("tree_minsamples",5,1,100,"Minimum samples in trees"));
    mainParams.addParam(Parameter("run_iters",30,1,100,"Execution iters"));
    mainParams.addParam(Parameter("help","","Display help message"));
}

void printOption(Parameter param)
{
    qDebug().noquote()<<"Parameter name:           "<<param.getName();
    qDebug().noquote()<<"\tParameter default value:"<<param.getValue();
    qDebug().noquote()<<"\tParameter purpose:      "<<param.getHelp();
}

void shouldTerminate()
{
    void done();
    done();
    qApp->exit(0);
    exit(0);
}

void    printHelp()
{
    qDebug().noquote()<<"MAIN PARAMETERS\n=================================================";
    for(int i=0;i<mainParams.countParameters();i++)
        printOption(mainParams.getParam(i));
    shouldTerminate();
}



void error(QString message)
{
    printf("Fatal error %s \n",message.toStdString().c_str());
    shouldTerminate();
}

void parseCmdLine(QStringList args)
{
    QString lastParam="";
    bool entered=false;
    for(int i=1;i<args.size();i++)
    {
        entered = true;
        if(args[i]=="--help") printHelp();
        QStringList lst = args[i].split("=");
        if(lst.size()<=1)
            error(QString("Fatal error %1 not an option").arg(args[i]));
        QString name = lst[0];
        QString value = lst[1];
        if(name.startsWith("--"))
            name = name.mid(2);
        if(value=="")
        {
            error(QString("Param %1 is empty.").arg(value));
        }
        bool foundParameter = false;
        //check in mainParams
        if(mainParams.contains(name))
        {
            mainParams.setParam(name,value);
            foundParameter=true;
        }
        if(!foundParameter)
            error(QString("Parameter %1 not found.").arg(name));
    }
    if(!entered)
        printHelp();

}


void init(QStringList args)
{
    makeParams();
    parseCmdLine(args);
}


void loadDatasets()
{
    if(mainParams.getParam("train_file").getValue()=="")
        error(QString("Input train file not provided"));
    trainSet = new Dataset(mainParams.getParam("train_file").getValue());
    if(mainParams.getParam("test_file").getValue()!="")
    {
        testSet = new Dataset(
            mainParams.getParam("test_file").getValue());
    }
}



void printStatistics()
{
    if(testSet==NULL) return;
    int count2=testSet->count();
    double test_error  = 0.0;
    double class_error = 0.0;

    vector<double> T;
    vector<double> O;
    for(int i=0;i<count2;i++)
    {
        double y1 = testSet->getYPoint(i);
        Data X = testSet->getXPoint(i);
        double y2 = rf->predict(X);
        test_error+=pow(y1-y2,2.0);
        int c1 = testSet->nearestClassIndex(y1);
        int c2 = testSet->nearestClassIndex(y2);
        T.push_back(c1);
        O.push_back(c2);
        if(c1!=c2) class_error+=1.0;
    }
    double precision = 0.0;
    double recall    = 0.0;
    printConfusionMatrix(T,O,precision,recall);
    printf("MSE TEST ERROR = %10.5lf\n",test_error/count2);
    printf("CLASS ERROR    = %10.2lf%%\n",class_error * 100.0/count2);
    average_test_error+=test_error/count2;
    average_class_error+=class_error * 100.0/count2;
    average_precision+=precision;
    average_recall+=recall;
}

void run()
{
    loadDatasets();
    random_seed=mainParams.getParam("random_seed").getValue().toInt();
    tree_ntrees = mainParams.getParam("tree_ntrees").getValue().toInt();
    tree_maxdepth = mainParams.getParam("tree_maxdepth").getValue().toInt();
    tree_minsamples = mainParams.getParam("tree_minsamples").getValue().toInt();


    vector<Data> X = trainSet->getAllXpoint();
    Data Y = trainSet->getAllYPoints();

    for(int iter=1;iter<=run_iters;iter++)
    {
        printf("EXECUTING RUN %d \n",iter);
        rf = new RandomForest(tree_ntrees,tree_maxdepth,tree_minsamples,random_seed);
        rf->fit(X,Y);
        printStatistics();
        delete rf;
        rf = NULL;
    }
    printf("AVERAGE STATISTICS\n");
    printf("AVERAGE TEST  ERROR: %10.5lg\n",average_test_error/run_iters);
    printf("AVERAGE CLASS ERROR: %10.5lf%%\n",average_class_error/run_iters);
    printf("AVERAGE PRECISION  : %10.5lg\n",average_precision/run_iters);
    printf("AVERAGE RECALL     : %10.5lg\n",average_recall/run_iters);
}

void done()
{
    if(trainSet!=NULL) delete trainSet;
    if(testSet!=NULL) delete testSet;
    if(rf!=NULL) delete rf;
}

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);
    setlocale(LC_ALL,"C");
    init(app.arguments());
    run();
    done();
    return 0;
}
