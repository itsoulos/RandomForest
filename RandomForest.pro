QT = core

CONFIG += c++17 cmdline

# You can make your code fail to compile if it uses deprecated APIs.
# In order to do so, uncomment the following line.
#DEFINES += QT_DISABLE_DEPRECATED_BEFORE=0x060000    # disables all the APIs deprecated before Qt 6.0.0

SOURCES += \
        CORE/dataset.cpp \
        CORE/parameter.cpp \
        CORE/parameterlist.cpp \
        TREE/randomforest.cpp \
        TREE/util.cpp \
        main.cpp

# Default rules for deployment.
qnx: target.path = /tmp/$${TARGET}/bin
else: unix:!android: target.path = /opt/$${TARGET}/bin
!isEmpty(target.path): INSTALLS += target

HEADERS += \
    CORE/dataset.h \
    CORE/parameter.h \
    CORE/parameterlist.h \
    TREE/randomforest.h \
    TREE/util.h
