#!/bin/bash

admin="../src/admin/admin.cpp"
geometry="../src/geometry/geometry.cpp"

# Seismic modeling scripts ----------------------------------------------------------------------------

modeling="../src/modeling/modeling.cu"

modeling_main="../src/modeling_main.cpp"

# Seismic migration scripts ----------------------------------------------------------------------------

migration="../src/migration/migration.cu"

migration_main="../src/migration_main.cpp"

# Compiler flags --------------------------------------------------------------------------------------

flags="-Xcompiler -fopenmp --std=c++11 --use_fast_math --relocatable-device-code=true -lm -lfftw3 -O3"

# Main dialogue ---------------------------------------------------------------------------------------

USER_MESSAGE="
-------------------------------------------------------------------------------
 \033[34meADRTM2D\033[0;0m ----------------------------------------------
-------------------------------------------------------------------------------
\nUsage:
    
    $ $0 -compile                  # To build ../bin/modeling.exe     
    $ $0 -modeling                 # To execute the modeling program                 
    $ $0 -migration                # To execute the migration program                 
-------------------------------------------------------------------------------
"

[ -z "$1" ] && 
{
	echo -e "\nYou didn't provide any parameter!" 
	echo -e "Type $0 -help for more info\n"
    exit 1 
}

case "$1" in

-h) 

	echo -e "$USER_MESSAGE"
	exit 0
;;

-compile) 

    echo -e "Compiling stand-alone executables!\n"

    echo -e "../bin/\033[31mmodeling.exe\033[m" 
    nvcc $admin $geometry $modeling $modeling_main $flags -o ../bin/modeling.exe

    # echo -e "../bin/\033[31mmigration.exe\033[m" 
    # nvcc $admin $geometry $modeling $migration $migration_main $flags -o ../bin/migration.exe

	exit 0
;;

-clean)

    rm ../bin/*.exe
    
    rm ../inputs/data/*.bin
    rm ../inputs/models/*.bin
    rm ../inputs/geometry/*.txt
    
    rm ../outputs/inages/*.bin
    rm ../outputs/snapshots/*.bin
    rm ../outputs/seismograms/*.bin
;;

-modeling) 

    ./../bin/modeling.exe parameters.txt
	
    exit 0
;;

* ) 

	echo -e "\033[31mERRO: Option $1 unknown!\033[m"
	echo -e "\033[31mType $0 -h for help \033[m"
	
    exit 3
;;

esac