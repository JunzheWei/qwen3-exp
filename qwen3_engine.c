/*

qwen3_engine.c

A minimal runtime for Qwen 3 models, sizes 4B and below, written from scratch in pure C.
Uses zero external code or libraries, except libc, libm, and cJSON.

For a speed bump, this may be compiled with OpenMP if your compiler supports it.

*/




//Include  e v e r y t h i n g
//Yes, we do actually use all of this stuff
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <errno.h>

//Unix-specific stuff
#include <unistd.h>
#include <fcntl.h>

#include "cJSON.h"









//Some fixed filenames we append to the given directory and look for
#define CONFIG_FILENAME "config.json"
#define MODEL_FILENAME "model.safetensors"
#define INDEX_FILENAME "model.safetensors.index.json"
#define TOKENIZER_FILENAME "tokenizer.json"

//The quantization group size
//I left this relatively small for better accuracy; 4-bit quant crunches models down quite a bit
#define Q_GROUP_SIZE 32

//Length of the buffer (in characters) to use for user-typed input
//If you're inputting more than 1MiB of text then uhh... why?
#define INPUT_BUFFER_SIZE 1048576

//All (well, most) typedefs are placed here, to prevent the compiler from complaining about not knowing what anything is
typedef struct model_layer model_layer;
typedef struct matrix matrix;
typedef struct q_matrix q_matrix;
typedef struct inf_workspace inf_workspace;
typedef struct model model;





//If requested, replace all quantized matrices with normal ones
#ifdef ALL_FLOATS
#define q_matrix matrix
#define create_qmatrix create_matrix
#define qmat_mul_mat mat_mul_mat
#define destroy_qmatrix destroy_matrix
#endif


//Macro to get control key codes, usage: C('X')
#define C(a) ((a)&~64)


//My own errno for error propogation
//yes, this was a last-minute hack, and no, I'm not really happy about it
int my_errno = 0;










/*
================================================================================
                                 Utility functions
================================================================================
*/



//Allocate a STRing buffer and Output the conCATenation of the two given strings
//Returns NULL on allocation failure, else returns a buffer that you must free when done
//Note: Like stdlib functions, don't pass NULL or malformed strings or it'll blow up
char *astrocat(const char *str1, const char *str2) {

    char *newstr = (char *) malloc(sizeof(char) * (strlen(str1) + strlen(str2) + 1));
    if (newstr == NULL) {
        return NULL;
    }

    strcpy(newstr, str1);
    strcat(newstr, str2);

    return newstr;

}



//Get the size of the given file and return it
//Returns -1 for failure (nonexistent file, etc)
off_t get_filesize(const char *filename) {

    FILE *file = fopen(filename, "rb");
    if (file == NULL) {
        return -1;
    }

    fseek(file, 0, SEEK_END);
    off_t filesize = ftello(file);

    fclose(file);

    return filesize;

}




//64-bit implementation of xorshift PRNG
//Source: https://en.wikipedia.org/wiki/Xorshift
//Slightly modified to fit my needs
uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}











/*
================================================================================
                                 Matrix code
================================================================================
*/



//Matrix struct
//Note: This isn't meant to be created/accessed/destroyed directly.  Use the functions instead.
struct matrix {

    //Public (read-only)
    int rows;                       //Size in rows
    int cols;                       //Size in columns

    //Private
    int row_stride;                 //Number of elements to skip forward in order to go down one row
    int col_stride;                 //Number of elements to skip forward in order to go forward one column
    uint8_t is_reference_window;    //Boolean.  If set, this is a window into another matrix's data, and we do not own *data.
                                    //Note: Nothing should care if this is a reference window or not except destroy_matrix()

    float *data;                    //The raw float data buffer, which gets accessed using the stride attributes

};




//Small helper to do the pointer math for matrix access
//This is the preferred way to access matrix elements in user code:
//float element = *mat_rowcol(x, row, col);
//*mat_rowcol(x, row, col) = element;
static inline float *mat_rowcol(matrix *x, int row, int col) {
    assert(row >= 0 && row < x->rows);
    assert(col >= 0 && col < x->cols);
    return x->data + x->row_stride * row + x->col_stride * col;
}


//If you want to access the elements like a flat array in row-major order, you may also use this
static inline float *mat_elem(matrix *x, int elem) {
    assert((elem/x->cols) >= 0 && (elem/x->cols) < x->rows);
    assert((elem%x->cols) >= 0 && (elem%x->cols) < x->cols);
    return mat_rowcol(x, elem/x->cols, elem%x->cols);
}




//Create a new matrix of the given size, and return a pointer to it
//Returns NULL on failure
//All matrix elements are initialized to zero
matrix *create_matrix(int rows, int cols) {

    assert(rows > 0 && cols > 0);

    //Allocate some memory for the thing
    matrix *x = (matrix *) malloc(sizeof(matrix));
    if (x == NULL) {
        return NULL;
    }

    //Initialize parameters
    x->rows = rows;
    x->cols = cols;
    x->row_stride = cols;
    x->col_stride = 1;
    x->is_reference_window = 0;

    //Allocate float buffer
    x->data = (float *) calloc(rows * cols, sizeof(float));

    //If it failed, make sure we don't leak and return failure
    if (x->data == NULL) {
        free(x);
        return NULL;
    }

    return x;

}




//Create a duplicate of another matrix
//Can be used to create a concrete version of a window if needed
//Returns NULL on failure
matrix *duplicate_matrix(matrix *base) {

    matrix *x = create_matrix(base->rows, base->cols);
    if (x == NULL) {
        return NULL;
    }

    for (int row = 0; row < x->rows; row++) {
        for (int col = 0; col < x->cols; col++) {
            *mat_rowcol(x, row, col) = *mat_rowcol(base, row, col);
        }
    }

    return x;

}



//Copy all elements of one matrix into another
//The matrices must have equal dimensions
void matcpy(matrix *dest, matrix *src) {

    assert(dest->cols == src->cols);
    assert(dest->rows == src->rows);

    for (int row = 0; row < dest->rows; row++) {
        for (int col = 0; col < dest->cols; col++) {
            *mat_rowcol(dest, row, col) = *mat_rowcol(src, row, col);
        }
    }

}




//Create an **empty** matrix window
//This MUST be initialized with set_matrix_window() before use!
matrix *create_empty_matrix_window(void) {

    //Allocate some remembery
    matrix *win = (matrix *) malloc(sizeof(matrix));
    if (win == NULL) {
        return NULL;
    }

    win->is_reference_window = 1;

    return win;

}



//Move where/what a matrix window points to
void set_matrix_window(matrix *win, const matrix *base, int rows, int cols, int row_offset, int col_offset) {

    assert(win != NULL);
    assert(base != NULL);
    assert(rows > 0 && cols > 0);
    assert(row_offset >= 0 && (row_offset + rows) <= base->rows);
    assert(col_offset >= 0 && (col_offset + cols) <= base->cols);
    assert(win->is_reference_window);

    //Init parameters
    win->rows = rows;
    win->cols = cols;
    win->row_stride = base->row_stride;
    win->col_stride = base->col_stride;

    //Move the data pointer to point to the first element in the window's view
    //That way the window thinks, for all intents and purposes, that this is all the data it has
    //It has no idea that its inherited stride values make no sense compared to its size, and it doesn't care
    win->data = base->data + row_offset * base->row_stride + col_offset * base->col_stride;

}





//Select a region of an existing matrix and return a window matrix by value
//Use this for stack-based windows that you don't need to live in the heap
matrix mat_select(const matrix *base, int rows, int cols, int row_offset, int col_offset) {

    assert(base != NULL);
    assert(rows > 0 && cols > 0);
    assert(row_offset >= 0 && (row_offset + rows) <= base->rows);
    assert(col_offset >= 0 && (col_offset + cols) <= base->cols);

    matrix win;

    //Init parameters
    win.is_reference_window = 1;
    win.rows = rows;
    win.cols = cols;
    win.row_stride = base->row_stride;
    win.col_stride = base->col_stride;

    //Move the data pointer to point to the first element in the window's view
    //That way the window thinks, for all intents and purposes, that this is all the data it has
    //It has no idea that its inherited stride values make no sense compared to its size, and it doesn't care
    win.data = base->data + row_offset * base->row_stride + col_offset * base->col_stride;

    return win;

}



//Create a new matrix window and return a pointer to it
//Returns NULL on failure
//This can be used both to read from and write to other matrices!
//If you want to concatenate multiple matrices, just create the destination
//matrix beforehand and write your results into windows of that matrix
//Note: You may create windows of windows and free them out of order,
//      but no window may outlive the base matrix that owns the float buffer
matrix *create_matrix_window(matrix *base, int rows, int cols, int row_offset, int col_offset) {

    matrix *win = create_empty_matrix_window();
    if (win == NULL) {
        return NULL;
    }

    win->is_reference_window = 1;

    set_matrix_window(win, base, rows, cols, row_offset, col_offset);

    return win;

}



//Deallocate a matrix
void destroy_matrix(matrix *x) {

    //No null deref, please
    if (x == NULL) {
        return;
    }

    //If we own the float buffer, delete it
    if (!x->is_reference_window) {
        free(x->data);
    }

    free(x);

}



//Transpose a matrix (modifies in-place)
static inline void mat_transpose(matrix *x) {

    //Swap around the row/col sizes
    int temp = x->rows;
    x->rows = x->cols;
    x->cols = temp;

    //And the stride values too
    temp = x->row_stride;
    x->row_stride = x->col_stride;
    x->col_stride = temp;

}




//Computes matrix multiplication of left * right -> out
//The output matrix must be of the proper dimensions to accept the result of the matrix multiplication
void mat_mul_mat(matrix *left, matrix *right, matrix *out) {

    assert(left != NULL && right != NULL && out != NULL);
    assert(left->cols == right->rows);
    assert(out->rows == left->rows);
    assert(out->cols == right->cols);


    //This is the number of elements in the shared dimension, we'll use it later
    int elements = left->cols;

    //Do the matmul
    //For every element in the output matrix
    #pragma omp parallel for
    for (int row = 0; row < out->rows; row++) {
        for (int col = 0; col < out->cols; col++) {
 
            //Accumulate the dot product of the corresponding row of left
            //and column of right into a double for extra precision
            double out_element = 0;     //Make sure to zero the damn thing first, idiot.  UB sucks.
            for (int i = 0; i < elements; i++) {
                out_element += *mat_rowcol(left, row, i) * *mat_rowcol(right, i, col);
            }

            *mat_rowcol(out, row, col) = out_element;
 
        }
    }

}



//Multiply every element in the matrix by a scalar
void mat_mul_scalar(matrix *x, float scalar) {
    for (int row = 0; row < x->rows; row++) {
        for (int col = 0; col < x->cols; col++) {
            *mat_rowcol(x, row, col) *= scalar;
        }
    }
}


//Adds one matrix to another, and stores the result in the first matrix
//The matrices must have equal dimensions
void mat_add_mat(matrix *acc, matrix *value) {

    assert(acc->rows == value->rows && acc->cols == value->cols);

    for (int row = 0; row < acc->rows; row++) {
        for (int col = 0; col < acc->cols; col++) {
            *mat_rowcol(acc, row, col) += *mat_rowcol(value, row, col);
        }
    }
}



//Multiply one matrix by another element-wise, and store the result in the first matrix
//The matrices must have equal dimensions
void mat_mul_mat_elementwise(matrix *acc, matrix *value) {

    assert(acc->rows == value->rows && acc->cols == value->cols);

    for (int row = 0; row < acc->rows; row++) {
        for (int col = 0; col < acc->cols; col++) {
            *mat_rowcol(acc, row, col) *= *mat_rowcol(value, row, col);
        }
    }
}



//Add a scalar to each element in a matrix
void mat_add_scalar(matrix *acc, float value) {
    for (int row = 0; row < acc->rows; row++) {
        for (int col = 0; col < acc->cols; col++) {
            *mat_rowcol(acc, row, col) += value;
        }
    }
}




//Testing functions, don't use normally please
/*
void print_matrix(matrix *x) {

    for (int row = 0; row < x->rows; row++) {
        printf("[");
        for (int col = 0; col < x->cols; col++) {
            printf("%f\t", *mat_rowcol(x, row, col));
        }
        printf("]\n");
    }

}
void fill_matrix(matrix *x, float *data) {
    for (int row = 0; row < x->rows; row++) {
        for (int col = 0; col < x->cols; col++) {
            *mat_rowcol(x, row, col) = data[row*x->cols+col];
        }
    }
}
*/













/*
================================================================================
                                 Quantized matrix code
================================================================================
*/


/*
Notes:

If the row size of a qmat is not a multiple of the group size, there will be a group at the end
of the row that is (cols % group_size) in size.  Keep this in mind for indexing.

We're using affine 4-bit quantization.  Each packed element is the index + 7.
To dequantize, do (q - 7) * scale
This means that 7 is our zero point, and value 15 is unused (which is fine)

For even indices, we store in the bottom of the byte.  For odd indicies, we store in the top of the byte.

*/



//Do not compile the quantized code if all-floats is requested
#ifndef ALL_FLOATS



//Le quantized matrix
struct q_matrix {

    int rows;               //Size in rows
    int cols;               //Size in columns

    int group_size;         //The quantization group size

    uint8_t *data;          //The raw bitpacked quantized data

    float *scale;           //The quantization scales for each group

};


//Create a quantized matrix from a normal one with the given quantization group size
//Returns NULL on failure
//TODO: rename `index` to `quant`, as it is no longer an index into a quantization LUT and doesn't make sense in the code anymore
q_matrix *create_qmatrix(matrix *base, int group_size) {

    //Idiot check
    //This used to be an assert, but I got lazy with error propogation
    //in create_qmatrix_and_destroy() so this needed to tolerate NULLs
    if (base == NULL) {
        return NULL;
    }

    //Calculate the number of groups per row, and total number of groups overall
    int groups_per_row = (base->cols / group_size);
    if (base->cols % group_size != 0) {  //Are we gonna have a tail group?
        groups_per_row++;
    }
    int total_groups = groups_per_row * base->rows;

    //Calculate how many uint8_t's we'll need to store our packed data
    int num_packed_elements = base->rows * base->cols / 2;
    if ((base->rows * base->cols) % 2 == 1) {
        num_packed_elements++;
    }


    //Allocate memory for everything
    q_matrix *x = (q_matrix *) malloc(sizeof(q_matrix));
    if (x == NULL) {
        return NULL;
    }
    x->data = (uint8_t *) calloc(num_packed_elements, sizeof(uint8_t)); // <- Use calloc here to avoid UB from reading uninitialized
    x->scale = (float *) malloc(sizeof(float) * total_groups);          //    memory when doing the bitpacking
    if (x->data == NULL || x->scale == NULL) {
        free(x->data);
        free(x->scale);
        free(x);
        return NULL;
    }

    //Set parameters
    x->rows = base->rows;
    x->cols = base->cols;
    x->group_size = group_size;



    //Go through the matrix and calculate the scale for each group
    for (int row = 0; row < x->rows; row++) {

        //In each row, we want to step through each group, and compute the scale
        //group is the group index in the row, not the absolute index
        for (int group = 0; group < groups_per_row; group++) {

            //In each group, we want to step through the elements and find the absval max
            //This is tricky, though, because the group can end prematurely at the end of a row
            //So we need a stop condition that accounts for this
            //The loop will stop if we reach the end of the group size OR the end of the row
            float absmax = 0;
            int elem_start = (row * x->cols) + (group * group_size);   //The starting point for this for loop
            for (int elem = elem_start; (elem < elem_start + group_size) && (elem < (row+1) * x->cols); elem++) {
                absmax = fmaxf(fabsf(*mat_elem(base, elem)), absmax);
            }

            //If we hit a group of all zeros, force the scale to something nonzero
            //because it can't be zero and it doesn't matter what it is if all elements are zero anyway
            if (absmax == 0) {
                absmax = 420.69f;   //haha funny number go brrrrrt
            }

            x->scale[groups_per_row * row + group] = absmax / 7.0f;

        }

    }



    //Aaaaaand now do the whole dance again to actually quantize the darn thing
    for (int row = 0; row < x->rows; row++) {
        for (int group = 0; group < groups_per_row; group++) {

            //Get the scale for this group
            float scale = x->scale[groups_per_row * row + group];

            //Run through the group and quantize it!
            //elem_start is calculated like that so we can account for groups at the end of a row that
            //are smaller than normal groups, and the for loop stop condition is
            //roughly "if we hit the end of the group or the end of the row"
            int elem_start = (row * x->cols) + (group * group_size);
            for (int elem = elem_start; (elem < elem_start + group_size) && (elem < (row+1) * x->cols); elem++) {


                //Figure out what our index *should* be
                int index = lrintf(*mat_elem(base, elem) / scale);

                //Now, figure out what it *actually* is
                if (index > 7) {
                    index = 7;
                }
                if (index < -7) {
                    index = -7;
                }

                //Shift the range over from [-7,7] to [0,14] and bitpack it
                index += 7;
                if ((elem & 1) == 0) {  //Even, store in bottom half of byte
                    x->data[elem>>1] = (x->data[elem>>1] & 0xF0) | index;
                } else {   //Odd, store in top half of byte
                    x->data[elem>>1] = (x->data[elem>>1] & 0x0F) | (index << 4);
                }


            }

        }
    }


    return x;

}



//Deallocate a q_matrix, pretty self-explanitory
void destroy_qmatrix(q_matrix *x) {

    if (x == NULL) {
        return;
    }

    free(x->data);
    free(x->scale);
    free(x);

}



//Left multiply a matrix by a quantized matrix
//Same as mat_mul_mat(), but takes a quantized matrix instead of a normal one for its left matrix
//TODO: rename `index` to `quant`, as it is no longer an index into a quantization LUT and doesn't make sense in the code anymore
void qmat_mul_mat(q_matrix *left, matrix *right, matrix *out) {

    assert(left != NULL && right != NULL && out != NULL);
    assert(left->cols == right->rows);
    assert(out->rows == left->rows);
    assert(out->cols == right->cols);

    //Convenience vars
    int group_size = left->group_size;
    int groups_per_row = (left->cols / group_size);
    if (left->cols % group_size != 0) {
        groups_per_row++;
    }

    //The shared dimension between the matrices
    int shared_dim = left->cols;


    //Run through every element in the output matrix
    #pragma omp parallel for
    for (int i = 0; i < (out->rows * out->cols); i++) {

        //Calculate some extra index vars
        int row = i / out->cols;
        int col = i % out->cols;

        //Accumulate the dot product into a double
        double out_element = 0;
        for (int j = 0; j < shared_dim; j++) {

            //Calculate the group index so we know which quantization scale to use
            int group = (row * groups_per_row) + (j / group_size);
            
            //Get our quantized element
            int index;
            if ((((left->cols * row) + j) & 1) == 0) {  //Even, get bottom half
                index = (left->data[((left->cols * row) + j) >> 1] & 0x0F);
            } else {   //Odd, get top half
                index = (left->data[((left->cols * row) + j) >> 1] & 0xF0) >> 4;
            }
    
            out_element += *mat_rowcol(right, j, col) * left->scale[group] * (index - 7);

        }

        *mat_rowcol(out, row, col) = out_element;

    }


}




//Same as create_qmatrix, but also destroy the base matrix
q_matrix *create_qmatrix_and_destroy(matrix *base, int group_size) {

    q_matrix *qmat = create_qmatrix(base, group_size);
    destroy_matrix(base);
    return qmat;

}




#else  //ALL_FLOATS

//If we're not using quantized matrices, use this no-op shim
//This was easier to do than adding conditionally compiled code to my safetensors loader :)
matrix *create_qmatrix_and_destroy(matrix *base, int group_size) {
    return base;
}

#endif  //ALL_FLOATS











/*
================================================================================
                                 BPE Tokenizer
================================================================================
*/





//Create a 256-element table that maps a byte to its BBPE token ID
//Arguments are an array of vocab strings, indexed by token ID, and the length of that array
//Returns NULL on failure
//
//The general process is to go through:
// - Create byte -> codepoint table
// - Create byte -> UTF-8 1-char string table from byte -> codepoint table
// - Search through the provided vocab, and find token IDs in it that match the strings
//We only do this work once, though, so it's not a big deal that it's complicated
//We use this table to do the initial tokenization of the user prompt text
int *create_byte_to_token_table(char **vocab_strings, int vocab_size) {


    //Table that maps byte values to a unicode codepoint
    int byte_to_codepoint[256] = {0};

    //Let through ASCII printable characters (33-126)
    for (int i = 33; i <= 126; i++) {
        byte_to_codepoint[i] = i;
    }

    //Let through Latin-1 printable characters, minus a few (161-172 and 174-255)
    for (int i = 161; i <= 172; i++) {
        byte_to_codepoint[i] = i;
    }
    for (int i = 174; i <= 255; i++) {
        byte_to_codepoint[i] = i;
    }

    //Take all of the yet-to-be-set elements and assign them with codepoints 256, 257, 258...
    int cur_codepoint = 256;
    for (int i = 0; i <= 255; i++) {
        if (byte_to_codepoint[i] == 0) {
            byte_to_codepoint[i] = cur_codepoint++;
        }
    }



    //Table that maps a byte to its UTF-8 character in a 1-char string
    //Our UTF-8 chars will only ever be 1 or 2 bytes, so 3 is fine here (2 bytes plus '\0')
    unsigned char byte_to_utf8[256][3] = {0};

    //Iterate over the codepoints
    for (int i = 0; i <= 255; i++) {

        int codepoint = byte_to_codepoint[i];

        //If it's less than 127, we just pass it through
        if (codepoint <= 127) {
            byte_to_utf8[i][0] = codepoint;
            byte_to_utf8[i][1] = '\0';
        }

        //If it's greater than 127, we need to do some bit twiddling
        //and map it into bytes as 110xxxxx 10xxxxxx
        else {
            byte_to_utf8[i][0] = ((codepoint >> 6) & 0x1F) | 0xC0;
            byte_to_utf8[i][1] = (codepoint & 0x3F) | 0x80;
            byte_to_utf8[i][2] = '\0';
        }

    }



    //Table that maps a byte to its token ID
    int *byte_to_token = (int *) calloc(256, sizeof(int));
    if (byte_to_token == NULL) {
        return NULL;
    }

    //Go through and find the token IDs from the vocab
    //This is done with a slow linear search, but that's okay because all of the
    //tokens we need to find are right at the start of the vocab anyway
    for (int i = 0; i <= 255; i++) {

        //We set this flag if we find the token before we exit the loop
        uint8_t found_token = 0;

        //Iterate through the vocab strings and try to find a match
        for (int j = 0; j < vocab_size; j++) {
            if (vocab_strings[j] != NULL) {     //Ignore tokens with no string instead of crashing
                if (strcmp((const char *)byte_to_utf8[i], vocab_strings[j]) == 0) {
                    byte_to_token[i] = j;
                    found_token = 1;
                    break;
                }
            }
        }

        //If we didn't find a token for this codepoint/string, clean up and bail because continuing is pointless
        //This should only happen if the vocab is bad/incomplete
        if (!found_token) {
            free(byte_to_token);
            return NULL;
        }

    }

    return byte_to_token;

}




/*

Convention note:

In the following code, I reference tok1, tok2, and tok3 a lot.
I thought of each merge rule as a set of 3 token IDs, such that:

tok1 + tok2 => tok3

That is, tok1 on the left and tok2 on the right are a "merge pair" that merges into tok3.

I coulda made it more obvious, but it made sense at the time and it's too late now, so just roll with it :)

*/


//Contains all of the merge rules, loaded in a format that's fast (enough) to search through
struct merge_rules {
    int **rules;    //Array of int arrays.  The outer array is indexed by tok1, and each int array contains (tok2, tok3, rank) triplets for each merge rule
                    //The `rank` is the global rank of the merge rule.  We need to track it to make sure we obey the *global* merge rule order (which matters)
    int *sizes;     //Array of sizes of the rule arrays in merge triplets (so size = num_ints_in_array / 3)
    int size;       //Size of the two above arrays (which should be model->vocab_size)
};

//Packed item for qsort()-ing
struct vocab_entry {
    int id;
    char *string;
};

//Comparison function for qsort()
//3 weeks later me says: I find your lack of const in this function disturbing
int compare_vocab_entry(const void *a, const void *b) {

    const struct vocab_entry *c = (const struct vocab_entry *) a;
    const struct vocab_entry *d = (const struct vocab_entry *) b;

    //Because reasons we have to properly handle NULL now, so just make sure it gets sorted to the end of the array
    if (c->string == NULL && d->string == NULL) {
        return 0;
    } else if (c->string == NULL) {
        return 1;
    } else if (d->string == NULL) {
        return -1;
    }

    return strcmp(c->string, d->string);

}



/*
Outdated snippet from the header below that was just too funny to delete:

// - A pointer to an int pointer pointer (pointer to array of int arrays) for the merge rules;
//   Create local int ** var and pass a pointer to it for this one

Even I can't really understand that, and I'm the one who wrote it XD
*/



//Parse the merges in the JSON (well, cJSON) into our indexed list of token merges
//Args are:
// - cJSON pointer to an array of two-element arrays that contain the merge pairs as strings
// - Array of vocab strings, indexed by token ID
// - Length of array of vocab strings
//
//Returns a struct containing all of the merge rules and assosciated metadata, or NULL on failure
struct merge_rules *create_merge_rules_struct(cJSON *merges, char **vocab_strings, int num_strings) {


    //Linear search is too slow, so we need to sort the vocab strings so we can do fast lookup by
    //string (which we need to do in order to convert the strings to token IDs), but we also need
    //to carry along the token IDs that are assosciated with the strings.  So, we create an array
    //of vocab_entry structs, which pack the string and ID into one element, and we sort that by the string member
    struct vocab_entry *vocab = (struct vocab_entry *) malloc(sizeof(struct vocab_entry) * num_strings);
    if (vocab == NULL) {
        return NULL;
    }
    for (int i = 0; i < num_strings; i++) {
        vocab[i].string = vocab_strings[i];
        vocab[i].id = i;
    }

    qsort(vocab, num_strings, sizeof(struct vocab_entry), compare_vocab_entry);




    //Allocate array of pointers to merge rule arrays and init to NULL
    int **merge_rules_by_token = (int **) malloc(sizeof(int *) * num_strings);
    if (merge_rules_by_token == NULL) {
        free(vocab);
        return NULL;
    }
    for (int i = 0; i < num_strings; i++) {
        merge_rules_by_token[i] = NULL;
    }

    //Allocate table of rule list sizes
    int *num_rules_per_token = calloc(num_strings, sizeof(int));   //All start as zero because calloc
    if (num_rules_per_token == NULL) {
        free(merge_rules_by_token);
        free(vocab);
        return NULL;
    }

    //Walk through each merge rule
    cJSON *rule = NULL;
    int index = 0;      //We need the index/loop counter, but cJSON_ArrayForEach() doesn't give us one, so we track it ourselves
    cJSON_ArrayForEach(rule, merges) {

        //Get the two token strings for this merge rule, and their concatenation as well
        char *str1 = rule->child->valuestring;
        char *str2 = rule->child->next->valuestring;
        char str3[strlen(str1) + strlen(str2) + 1];     //yay for VLAs so we don't have to touch the heap for trivial stuff like this
        strcpy(str3, str1);
        strcat(str3, str2);

        //Initialize our three token IDs with a guard value
        int tok1 = -1, tok2 = -1, tok3 = -1;

        //Do a binary search through the vocab and try to find our tokens
        char *strs[] = {str1, str2, str3};
        int *toks[] = {&tok1, &tok2, &tok3};
        for (int i = 0; i <= 2; i++) {
        
            //bsearch() needs a equivalent result element to compare against the data with the comparison function
            struct vocab_entry key;
            key.string = strs[i];

            //Search!
            struct vocab_entry *result = bsearch(&key, vocab, num_strings, sizeof(struct vocab_entry), compare_vocab_entry);
            if (result != NULL) {
                *toks[i] = result->id;
            }

        }



        //Did we find them?  If not, clean up and bail
        if (tok1 == -1 || tok2 == -1 || tok3 == -1) {
            for (int i = 0; i < num_strings; i++) {
                free(merge_rules_by_token[i]);
            }
            free(merge_rules_by_token);
            free(num_rules_per_token);
            free(vocab);
            return NULL;
        }

        //If we *did* find them, grow the rule list for tok1, and add the rule to it
        num_rules_per_token[tok1] += 1;
        int *temp_ptr = realloc(merge_rules_by_token[tok1], sizeof(int) * num_rules_per_token[tok1] * 3);
        
        if (temp_ptr != NULL) {
            merge_rules_by_token[tok1] = temp_ptr;
        } else {
            for (int i = 0; i < num_strings; i++) {
                free(merge_rules_by_token[i]);
            }
            free(merge_rules_by_token);
            free(num_rules_per_token);
            free(vocab);
            return NULL;
        }
        
        merge_rules_by_token[tok1][(num_rules_per_token[tok1]-1) * 3] = tok2;
        merge_rules_by_token[tok1][((num_rules_per_token[tok1]-1)*3)+1] = tok3;
        merge_rules_by_token[tok1][((num_rules_per_token[tok1]-1)*3)+2] = index;

        index++;

    }

    //Allocate a return struct, populate it, and return it
    struct merge_rules *rules_struct = malloc(sizeof(struct merge_rules));
    if (rules_struct == NULL) {
        for (int i = 0; i < num_strings; i++) {
            free(merge_rules_by_token[i]);
        }
        free(merge_rules_by_token);
        free(num_rules_per_token);
        free(vocab);
        return NULL;
    }

    rules_struct->rules = merge_rules_by_token;
    rules_struct->sizes = num_rules_per_token;
    rules_struct->size = num_strings;

    free(vocab);    //No, please don't leak 2MB of memory, thanks

    return rules_struct;

}



//Do the BBPE tokenizer token merging.
//Args are:
// - Array of token IDs
// - Length of that array
// - Pointer to our merge rules struct
//
//Returns the total number of tokens post-merging
//
//Note: We modify *tokens, and store our merged set there, but only the
//first n (n is returned from the function) tokens are the result (the rest is garbage)
//If you want, realloc() the array to sizeof(int) * n afterwards
int merge_tokens(int *tokens, int num_tokens, struct merge_rules *merge_struct) {

    //Convenience unpack
    int **rules_per_token = merge_struct->rules;
    int *size_per_token = merge_struct->sizes;
    int vocab_size = merge_struct->size;


    //Begin merging loop!
    while (1) {

        //Setup and initialize the rank and tok3 arrays
        
        //It's very inefficient to update the *entire* pair_tok3/pair_rank arrays *every loop iteration* instead of
        //just updating what we change when we merge token pairs, but screw it, I just want to get this working
        //Update: This is actually waaaaaaaaay more than performant enough for my needs, so I'm not going to bother changing it

        //Check if we only have 1 token, and if so, just return
        //If we somehow have 0 or negative tokens, also return because the calling code has obviously gone pear-shaped
        if (num_tokens < 2) {
            return num_tokens;
        }

        int pair_rank[num_tokens - 1];
        int pair_tok3[num_tokens - 1];

        //Loop once for every token pair
        for (int i = 0; i < num_tokens - 1; i++) {

            //Get a token pair from the array
            int tok1 = tokens[i];
            int tok2 = tokens[i+1];
            
            //Set the output token and rank to a sentinel value.  If it stays like this then there's no merge for this pair
            pair_tok3[i] = -1;
            pair_rank[i] = -1;

            //If we have a list of merge rules, run through it and try to find a match for tok2
            //If we find one, write it into pair_rank and pair_tok3 and stop looping
            if (rules_per_token[tok1] != NULL) {
                for (int j = 0; j < size_per_token[tok1]; j++) {
                    if (rules_per_token[tok1][j * 3] == tok2) {
                        pair_tok3[i] = rules_per_token[tok1][(j * 3) + 1];
                        pair_rank[i] = rules_per_token[tok1][(j * 3) + 2];
                        break;
                    }
                }
            }

        }


        //Check for our stop condition: all tok3's are -1, or "no more possible merges"
        uint8_t stop = 1;
        for (int i = 0; i < num_tokens - 1; i++) {
            if (pair_tok3[i] != -1) {
                stop = 0;
                break;
            }
        }
        if (stop) {
            break;
        }


        //Find the lowest-rank merge pair
        int lowest_rank = INT_MAX;
        for (int i = 0; i < num_tokens - 1; i++) {
            if (pair_rank[i] < lowest_rank && pair_rank[i] != -1) {
                lowest_rank = pair_rank[i];
            }
        }


        //Walk through the token list and merge tokens and insert null tokens as we go
        //Note: We increment i in the loop body because we don't want to try to merge the null token we just inserted
        //      Trying to do so would be silly, yanno?
        for (int i = 0; i < num_tokens - 1; i++) {
            if (pair_rank[i] == lowest_rank) {
                tokens[i] = pair_tok3[i];
                tokens[i+1] = -1;
                i++;
            }
        }

        //Compact the token array, count null tokens, and update total token count
        int r = 0, w = 0;   //Read and write indicies
        int nulls = 0;      //The number of null tokens we found
        while (r < num_tokens) {
            if (tokens[r] != -1) {
                tokens[w] = tokens[r];
                r++;
                w++;
            } else {
                r++;
                nulls++;
            }
        }
        num_tokens -= nulls;

    }

    return num_tokens;

}





//Takes a string, and tokenizes it, returning an allocated string of tokens
//Arguments:
//- Input string
//- The merge rule struct
//- The char/byte to token table
//
//Returns a string of tokens, terminated by -1, or NULL on failure
int *tokenize_string(unsigned char *input_string, struct merge_rules *merges, int *char_to_token) {

    //Allocate memory for the token buffer
    int num_tokens = strlen(input_string);
    int *tokens = malloc(sizeof(int) * (num_tokens + 1));   //Allocate one more for the terminator (in case no tokens are merged)
    if (tokens == NULL) {
        return NULL;
    }

    //Do the initial tokenization
    for (int i = 0; i < num_tokens; i++) {
        tokens[i] = char_to_token[input_string[i]];
    }

    //Merge them
    num_tokens = merge_tokens(tokens, num_tokens, merges);

    //Add terminator
    tokens[num_tokens] = -1;

    //Shrink the array afterward to however many tokens are left
    int *temp = realloc(tokens, sizeof(int) * (num_tokens + 1));    //Again, +1 for the terminator
    if (temp == NULL) {
        free(tokens);
        return NULL;
    }
    tokens = temp;

    return tokens;

}




//Takes a vocab string, decodes it from the UTF-8 back into raw bytes, and prints it out
void print_vocab_string(unsigned char *string) {


    //First, do the whole rigamarole to calculate the byte-to-codepoint table again

    //Table that maps byte values to a unicode codepoint
    int byte_to_codepoint[256] = {0};

    //Let through ASCII printable characters (33-126)
    for (int i = 33; i <= 126; i++) {
        byte_to_codepoint[i] = i;
    }

    //Let through Latin-1 printable characters, minus a few (161-172 and 174-255)
    for (int i = 161; i <= 172; i++) {
        byte_to_codepoint[i] = i;
    }
    for (int i = 174; i <= 255; i++) {
        byte_to_codepoint[i] = i;
    }

    //Take all of the yet-to-be-set elements and assign them with codepoints 256, 257, 258...
    int cur_codepoint = 256;
    for (int i = 0; i <= 255; i++) {
        if (byte_to_codepoint[i] == 0) {
            byte_to_codepoint[i] = cur_codepoint++;
        }
    }




    //Find the max value (it won't be very big)
    int max = 0;
    for (int i = 0; i <= 255; i++) {
        if (byte_to_codepoint[i] > max) {
            max = byte_to_codepoint[i];
        }
    }

    //Create a reverse table that goes back the other way, from codepoints to bytes
    int codepoint_to_byte[max+1];
    for (int i = 0; i <= 255; i++) {
        codepoint_to_byte[byte_to_codepoint[i]] = i;
    }


    //Print the vocab string
    for (int i = 0; string[i] != '\0'; i++) {

        //Get the first byte of the (potentially two-byte) UTF-8 character
        int c = string[i];

        //Convert the UTF-8 character to a unicode codepoint, fetching an additional byte if needed
        int codepoint;
        if (c > 127) {
            i++;
            codepoint = ((c & 0b00011111) << 6) | (string[i] & 0b00111111);
        } else {
            codepoint = c;
        }

        //Print out the resultant byte
        putchar(codepoint_to_byte[codepoint]);

    }

}













/*
================================================================================
                                 Math garbagio
================================================================================
*/


//Convert a bf16 to 32-bit float using a fast memcpy() operation
//We can do this because with IEEE-754, bf16 is the top two bytes of a 32-bit float
//The lower two bytes are just extra precision for the mantissa, and will be set to zero
static inline float bf16tof(uint16_t bf) {
    uint32_t u = ((uint32_t) bf) << 16;
    float f = 0;
    memcpy(&f, &u, sizeof(f));
    return f;
}


//Compute the RMSNorm of a given column vector with the given weights and epsilon
void column_vector_rmsnorm(matrix *x, matrix *weights, float epsilon) {

    assert(x->cols == 1 && weights->cols == 1);
    assert(x->rows == weights->rows);

    //FP accumulator
    double acc = 0;

    for (int i = 0; i < x->rows; i++) {
        float element = *mat_rowcol(x, i, 0);
        element *= element;
        acc += element;
    }

    acc /= x->rows;

    acc += epsilon;

    acc = sqrt(acc);

    acc = 1.0f / acc;

    mat_mul_scalar(x, acc);
    mat_mul_mat_elementwise(x, weights);

}




//Scale probabilities in a column vector so they add to 1
void column_vector_probnorm(matrix *x) {

    assert(x->cols == 1);

    double sum = 0;
    for (int i = 0; i < x->rows; i++) {
        sum += *mat_rowcol(x, i, 0);
    }

    sum = 1.0f / sum;

    mat_mul_scalar(x, sum);

}





//Apply RoPE to each column vector of the given matrix with the given
//theta and offset into the context (offset = 0 means this batch is at the beginning of context)
void matrix_rope_twist(matrix *mat, int offset, float theta) {

    assert(mat->rows % 2 == 0);

    for (int col = 0; col < mat->cols; col++) {

        //The points we need to rotate are **NOT** stored in pairs like [x1, y1, x2, y2, ...]
        //They're stored like, [x1, x2, ... , y1, y2, ...]
        //So we have to index the column accordingly
        //This is the problem that was causing the logits to go all over the place.  Finally figured out that Qwen 3 actually
        //stores all x's then all y's instead of pairs, and it's fixed in like 3 lines of code.  And it only took me a MONTH to fix this!
        //I really hate programming sometimes.  But at least it actually WORKS now.
        for (int row = 0; row < (mat->rows / 2); row++) {

            //Calculate the rotation angle with a gnarly formula
            float angle = (col + offset) * powf(theta, ((float) -row * 2) / ((float) mat->rows) );
            
            //Then, get the sine and cosine of that angle...
            float s = sinf(angle), c = cosf(angle);

            //..and the x and y of the point we're rotating...
            float x = *mat_rowcol(mat, row, col);
            float y = *mat_rowcol(mat, row + (mat->rows / 2), col);

            //...and apply the corresponding rotation matrix to it
            //(trust me, it's a rotation matrix if you squint :)
            *mat_rowcol(mat, row, col)                   = x*c - y*s;
            *mat_rowcol(mat, row + (mat->rows / 2), col) = y*c + x*s;

        }

    }

}




//SiLU Activation function
static inline float swish(float x) {
    return x / (1 + expf(-x));
}




//Compute softmax on the given column vector
//Note: Modifies in place, make a copy if you need to retain the original data
void column_vector_softmax(matrix *x) {

    assert(x->cols == 1);

    //Find the max so we can subtract it from all elements in the actual calculation below
    //This preserves numerical stability by ensuring that stuff wants to
    //dwindle to zero more than it wants to blow up to infinity
    float max = -FLT_MAX;
    for (int row = 0; row < x->rows; row++) {
        float value = *mat_rowcol(x, row, 0);
        if (value > max) {
            max = value;
        }
    }

    double acc = 0;
    for (int row = 0; row < x->rows; row++) {
        *mat_rowcol(x, row, 0) = expf(*mat_rowcol(x, row, 0) - max);
        acc += *mat_rowcol(x, row, 0);
    }

    acc = 1/acc;
    mat_mul_scalar(x, acc);

}










/*
================================================================================
                                 Model loader
================================================================================
*/



//A single model layer/transformer block, and its weights
struct model_layer {

    //Pre-attention normalization weights
    matrix *input_norm;

    //QKV pre-head weights
    q_matrix *q;
    q_matrix *k;
    q_matrix *v;

    //QK norm weights
    matrix *q_norm;
    matrix *k_norm;

    //MHA output down-project weights
    q_matrix *o;

    //Post-attention normalization weights
    matrix *post_attention_norm;

    //Up-project, gate, and down-project MLP weights
    q_matrix *up_proj;
    q_matrix *gate_proj;
    q_matrix *down_proj;

};

//Set everything to NULL
void init_model_layer(model_layer *l) {
    l->input_norm = NULL;
    l->q = NULL;
    l->k = NULL;
    l->v = NULL;
    l->q_norm = NULL;
    l->k_norm = NULL;
    l->o = NULL;
    l->post_attention_norm = NULL;
    l->up_proj = NULL;
    l->gate_proj = NULL;
    l->down_proj = NULL;
}



//Model parameters and data
struct model {

    //Parameters
    int hidden_dim;             //Size of the embedding vectors, between MHA and MLP, etc
    int head_dim;               //Size of the multi-head attention per-head stuff
    int mlp_dim;                //Intermediate size in the MLP blocks
    int num_q;                  //Number of Q heads (also total number of MHA heads)
    int num_kv;                 //Number of KV heads

    float rms_epsilon;          //Epsilon for RMSNorm calculations
    float rope_theta;           //Theta for RoPE

    int stop_token;             //The end-of-text/end-of-stream/end-of-turn token; <|im_end|>

    //Model stuff
    int num_layers;                 //Number of MHA + MLP layers in the model
    model_layer *layers;            //The per-layer weights

    //The one-off weights
    matrix *embedding_vectors;      //Matrix of embedding vectors  NOTE: This is BIG.  Like 1.5GB big.  Consider quantizing.
    matrix *final_norm;             //Final normalization weights

    //Sampling parameters
    int top_k;                      //Maximum number of tokens to keep
    float top_p;                    //Maximun total probability mass to keep
    float min_p;                    //Cutoff below which a token will be discarded
    float temperature;              //The temperature parameter
    
    float rep_penalty;              //The repitition penalty per repeated token (something like 1.1 or whatever)
    int penalty_window;             //How far back (in tokens) to look in order to apply the repeat penalty (something like 128 tokens)



    //Note: These never get populated; they're just here to be here for whever I get around to actually loading the
    //      tokenizer properly, and I want to put it here
    //Tokenizer stuff
    int vocab_size;             //Total number of tokens in the model vocabulary
    char **vocab_strings;       //Vocab strings, indexed by token
    struct merge_rules *merges; //The merges struct for the tokenizer

};

void init_model(struct model *m) {

    m->hidden_dim = 0;
    m->head_dim = 0;
    m->mlp_dim = 0;
    m->num_q = 0;
    m->num_kv = 0;

    m->rms_epsilon = 0;
    m->rope_theta = 0;

    m->vocab_size = 0;
    m->vocab_strings = NULL;
    m->merges = NULL;

    m->stop_token = 0;

    m->num_layers = 0;
    m->layers = NULL;

    m->embedding_vectors = NULL;
    m->final_norm = NULL;    

    //Guard value, in case we forget to initialize these
    //If stuff is wonky I can at least see in GDB that I forgor to init them
    m->top_k = -1;
    m->top_p = -1;
    m->min_p = -1;
    m->temperature = -1;
    m->rep_penalty = -1;
    m->penalty_window = -1;

}







//Get the header size from an open safetensors file
//Returns 0 on error
uint64_t get_safetensors_header_size(FILE *file) {

    //TODO: check this call
    fseek(file, 0, SEEK_SET);

    //Get the metadata size
    uint64_t meta_size = 0;
    for (int i = 0; i <= 7; i++) {
        uint8_t temp;
        if (fread(&temp, 1, 1, file) != 1) {
            return 0;
        }
        meta_size |= ((uint64_t) temp) << (i * 8);  //Load the bytes in one at a time, little-endian order
    }

    return meta_size;

}





//Load the metadata JSON from the given open safetensors file, and return as cJSON data structure
//Return NULL instead on failure
//TODO: comment this thing
cJSON *load_metadata_from_safetensors_file(FILE *file) {

    if (file == NULL) {
        return NULL;
    }

    //TODO: check this call
    fseek(file, 0, SEEK_SET);

    //Get the metadata size
    uint64_t meta_size = get_safetensors_header_size(file);
    if (meta_size == 0) {
        return NULL;
    }

    char *meta_json_buffer = (char *) malloc(sizeof(char) * meta_size);
    if (meta_json_buffer == NULL) {
        return NULL;
    }

    //TODO: check this call
    fseek(file, 8, SEEK_SET);

    if (fread(meta_json_buffer, meta_size, 1, file) != 1) {
        free(meta_json_buffer);
        return NULL;
    }

    cJSON *metadata = cJSON_ParseWithLength(meta_json_buffer, meta_size);
    free(meta_json_buffer);

    return metadata;    //If the JSON parse failed we still correctly return NULL here

}




//Load and parse a JSON file.  Returns the cJSON structure, or NULL on failure
cJSON *parse_json_file(const char *filename) {

    //Open le file
    FILE *file = fopen(filename, "rb");
    if (file == NULL) {
        return NULL;
    }

    //Get le filesize
    fseek(file, 0, SEEK_END);
    off_t filesize = ftello(file);
    if (filesize < 1) {
        fclose(file);
        return NULL;
    }
    fseek(file, 0, SEEK_SET);


    //Get le buffer
    char *buffer = (char *) malloc(sizeof(char) * filesize);
    if (buffer == NULL) {
        fclose(file);
        return NULL;
    }

    //Read in le JSON
    if (fread(buffer, filesize, 1, file) != 1) {
        free(buffer);
        fclose(file);
        return NULL;
    }
    fclose(file);

    //Parse le JSON
    cJSON *json = cJSON_ParseWithLength(buffer, filesize);
    free(buffer);
    if (json == NULL) {
        return NULL;
    }

    return json;

}






//Load the important values from config.json into a model struct
//Returns 1 on sucess, 0 on failure
//Note: If we return failure, some elements in the given model may be set, or they may not be.
uint8_t load_config_json(struct model *model, const char *filename) {

    //Parse the JSON file
    cJSON *json = parse_json_file(filename);
    if (json == NULL) {
        return 0;
    }

    //Tables of thingses to get, so we can make the code less repetitive
    //...and yeah I know this is kind of ugly, but there's not much of a better
    //way to do this sort of work in C unless you want to do cursed junk with macros
    int *model_ints[8] = {&model->hidden_dim,
                          &model->head_dim,
                          &model->mlp_dim,
                          &model->num_q,
                          &model->num_kv,
                          &model->vocab_size,
                          &model->num_layers,
                          &model->stop_token};
    char *model_int_keys[8] = {"hidden_size",
                               "head_dim",
                               "intermediate_size",
                               "num_attention_heads",
                               "num_key_value_heads",
                               "vocab_size",
                               "num_hidden_layers",
                               "eos_token_id"};

    float *model_floats[2] = {&model->rms_epsilon, &model->rope_theta};
    char *model_float_keys[2] = {"rms_norm_eps", "rope_theta"};


    //Get all of the integer stuff
    for (int i = 0; i < 8; i++) {
        cJSON *element = cJSON_GetObjectItemCaseSensitive(json, model_int_keys[i]);
        if (element == NULL) {
            cJSON_Delete(json);
            return 0;
        }
        *model_ints[i] = element->valueint;
    }

    //Get the float stuff
    for (int i = 0; i < 2; i++) {
        cJSON *element = cJSON_GetObjectItemCaseSensitive(json, model_float_keys[i]);
        if (element == NULL) {
            cJSON_Delete(json);
            return 0;
        }
        *model_floats[i] = (float) element->valuedouble;
    }

    cJSON_Delete(json);
    return 1;

}





//Little wrapper so we can have some saner function prototypes when passing a buncha junk around
//For clarity on what all of this stuff is, look in load_model_from_dir() where we populate it
struct safetensors_data {
    int num_model_files;
    FILE **model_files;
    cJSON *index;
    cJSON **headers;
    uint8_t have_index;
};



//Load the model weights specified by the string into a matrix from the safetensors file(s)
//This function will make more sense if you read load_model_from_dir() first
//Returns NULL on failure
matrix *load_weights_from_safetensors(struct safetensors_data st, const char *string) {

    //Figure out what file to access
    int file_num;
    if (st.have_index) {
        cJSON *item = cJSON_GetObjectItemCaseSensitive(st.index, string);
        if (item == NULL) {
            return NULL;
        }
        file_num = item->valueint;
    } else {
        file_num = 0;
    }
    FILE *file = st.model_files[file_num];


    //Find the weights we want to load
    cJSON *weight_def = cJSON_GetObjectItemCaseSensitive(st.headers[file_num], string);
    if (weight_def == NULL) {
        return NULL;
    }

    //Check if the weights are not in BF16 format, and fail if so because we dont
    //know how to handle anything else at the moment
    cJSON *dtype = cJSON_GetObjectItemCaseSensitive(weight_def, "dtype");
    if (strcmp(dtype->valuestring, "BF16") != 0) {
        return NULL;
    }

    //Get some things
    cJSON *shape = cJSON_GetObjectItemCaseSensitive(weight_def, "shape");
    cJSON *data_offsets = cJSON_GetObjectItemCaseSensitive(weight_def, "data_offsets");

    //Allocate our matrix (either a full matrix or just a column vector)
    matrix *mat = NULL;
    int shape_len = cJSON_GetArraySize(shape);
    if (shape_len == 1) {
        mat = create_matrix(shape->child->valueint, 1);
    }
    if (shape_len == 2) {
        mat = create_matrix(shape->child->valueint, shape->child->next->valueint);
    }
    if (mat == NULL) {   //If allocation failed, or the shape isn't 1D or 2D
        return NULL;
    }

    //Read our file offsets
    uint64_t header_size = get_safetensors_header_size(file);
    if (header_size == 0) {
        destroy_matrix(mat);
        return NULL;
    }  //TODO: Figure out if there's a better way to do this than casting double to off_t, because this is bad and needs to be fixed
    off_t start = ((off_t) data_offsets->child->valuedouble) + 8 + header_size;
    off_t end = ((off_t) data_offsets->child->next->valuedouble) + 8 + header_size;
    off_t length = end - start;


    //Seek to the start of our data
    if (fseeko(file, start, SEEK_SET) != 0) {
        destroy_matrix(mat);
        return NULL;
    }

    //Read in our data!
    for (int i = 0; i < length/2; i++) {

        //Explicitly read in two bytes and bit twiddle them into a 16-bit value
        //Is it pedantic?  Yes, but I'm not gonna be bit by endianness problems
        uint8_t buf[2];
        if (fread(buf, 2, 1, file) != 1) {
            destroy_matrix(mat);
            return NULL;
        }

        *mat_elem(mat, i) = bf16tof((((uint16_t) buf[1]) << 8) | buf[0]);

    }

    return mat;

}








//Try to load the model from the given dir, and return NULL if it failed
//This doesn't load the tokenizer stuff though, soo... do that yourself :P
//Note: this assumes the dirname has a trailing path separator
model *load_model_from_dir(const char *dirname) {

    my_errno = 0;

    //Fail flag, we set this to true/1 if something goes wrong anywhere
    uint8_t fail_flag = 0;

    //Create some filenames
    char *config_filename = astrocat(dirname, CONFIG_FILENAME);
    char *model_filename  = astrocat(dirname, MODEL_FILENAME);
    char *index_filename  = astrocat(dirname, INDEX_FILENAME);
    if (config_filename == NULL || model_filename == NULL || index_filename == NULL) {
        free(config_filename);
        free(model_filename);
        free(index_filename);
        return NULL;
    }

    //Allocate a model struct
    model *model = malloc(sizeof(struct model));
    if (model == NULL) {
        free(config_filename);
        free(model_filename);
        free(index_filename);
        return NULL;
    }
    init_model(model);

    //Load the config file into the model struct
    if (!load_config_json(model, config_filename)) {

        //Tell calling code we couldn't find any model in this dir
        my_errno = ENOENT;

        free(config_filename);
        free(model_filename);
        free(index_filename);
        free(model);
        return NULL;

    }


    //Allocate and init an array of model_layer structs for the model weights
    model->layers = (model_layer *) malloc(sizeof(model_layer) * model->num_layers);
    if (model->layers == NULL) {
        free(config_filename);
        free(model_filename);
        free(index_filename);
        free(model);
        return NULL;
    }
    for (int i = 0; i < model->num_layers; i++) {
        init_model_layer(&model->layers[i]);
    }



    //Okaaaayyyy... this is where stuff gets complicated

    //If we have an index file, we need to parse it and all of that fun junk
    //and refer to it later on to properly dispatch our file access.  But if we
    //*don't* have one, we fall back to reading from a single file for all weights.
    //What follows is a little jank, but honestly it's the cleanest way I can think
    //of to do this because dynamic data indirection and dispatch in C generally sucks


    //First, check if we're dealing with a single model file or a bunch of shards and an index file, or if neither, fail
    //Is this code extremely verbose and pedantic?  Yes, yes it is.
    uint8_t have_index_file;

    off_t index_size = get_filesize(index_filename);
    off_t model_size = get_filesize(model_filename);

    if (model_size < 1 && index_size < 1) {  // < 1 catches both 0 and -1 returns (empty or nonexistant files)

        //Tell calling code we couldn't find any model in this dir
        my_errno = ENOENT;

        fail_flag = 1;
        goto fail;   //Go straight to jai- I mean fail.  Do not pass go, do not collect $200.

    }

    if (index_size > 0) {
        have_index_file = 1;
    }
    else if (model_size > 0) {
        have_index_file = 0;
    }




    //Then, define all of our stuff here, so we can do unified cleanup at the end
    FILE **model_files = NULL;  //An array of FILE * that we grow/populate while we're reading the index JSON
                                //In the case of not having an index file, it will contain exactly one FILE *
    int num_model_files = 0;    //Size of above (1, if no index file)
    cJSON *index = NULL;        //The cJSON index structure.  When we read it in initially, it contains string
                                //filenames for each value.  But as we open the referenced files, we replace the
                                //strings with integer indices into our open file array for easy (lazy) lookup
                                //while loading our weights.  It's not really more performant because AFAIK cJSON
                                //just does linear search on the linked list anyway, but being able to just do
                                //cJSON_GetObjectItemCaseSensitive() and get an integer index back is very nice
    cJSON **st_headers = NULL;  //Array of cJSON structures, one for each open file's safetensors header


    //If we have an index file, load it and parse it
    if (have_index_file) {

        //Load the index
        cJSON *json = parse_json_file(index_filename);
        if (json == NULL) {
            fail_flag = 1;
            goto fail;
        }

        //Get the weight map out of it (which is all we care about)
        index = cJSON_DetachItemFromObjectCaseSensitive(json, "weight_map");
        cJSON_Delete(json);
        if (index == NULL) {
            fail_flag = 1;
            goto fail;
        }


        //Go through the whole thing and open unique files as we find them, and replace the values with integer indices
        cJSON *item = index->child;
        while (item != NULL) {

            //If we encounter a new file that we haven't converted to an index yet
            if (cJSON_IsString(item)) {

                //Bump the count and allocate space for another file pointer
                //We use a temp pointer here, because if we don't and realloc() returns NULL, we leak the original block of memory
                //Memory leaks are not very good, in case you were wondering
                num_model_files++;
                FILE **temp = realloc(model_files, sizeof(FILE *) * num_model_files);
                if (temp == NULL) {
                    fail_flag = 1;
                    goto fail;
                }
                model_files = temp;

                //Open the given file
                //TODO: check this astrocat() call
                char *filepath = astrocat(dirname, item->valuestring);
                model_files[num_model_files-1] = fopen(filepath, "rb");
                free(filepath);
                if (model_files[num_model_files-1] == NULL) {
                    fail_flag = 1;
                    goto fail;
                }

                //Walk through the entire list, and replace any string items with a matching valuestring with an integer index
                //TODO: check the below strdup() call as well
                char *filename = strdup(item->valuestring);   //We need to duplicate this because we're going to nuke it
                item = index->child;
                while (item != NULL) {

                    if (cJSON_IsString(item)) {
                        if (strcmp(filename, item->valuestring) == 0) {
                            char *key = strdup(item->string);
                            cJSON_ReplaceItemInObjectCaseSensitive(index, key, cJSON_CreateNumber(num_model_files - 1));
                            free(key);
                            item = index->child;   //Start over every time to guarantee no dangling pointers, slightly inefficient, but I don't care
                            continue;
                        }
                    }

                    item = item->next;

                }
                free(filename);

                //Skip back to the beginning, and start over
                item = index->child;
                continue;

            }

            item = item->next;

        }

    } else {  //If we don't have an index file, just open the one stinking file

        num_model_files = 1;
        model_files = malloc(sizeof(FILE *));
        model_files[0] = fopen(model_filename, "rb");
        if (model_files[0] == NULL) {
            fail_flag = 1;
            goto fail;
        }

    }


    //Now that **that** is over with, load the JSON headers from all of our safetensors files
    //Note that our loader function returns NULL on error
    st_headers = malloc(sizeof(cJSON *) * num_model_files);
    if (st_headers == NULL) {
        fail_flag = 1;
        goto fail;
    }
    for (int i = 0; i < num_model_files; i++) {
        st_headers[i] = load_metadata_from_safetensors_file(model_files[i]);
    }
    for (int i = 0; i < num_model_files; i++) {
        if (st_headers[i] == NULL) {
            fail_flag = 1;
            goto fail;
        }
    }


    //Pack all of this crap into a struct so passing it around doesn't make me hate existing
    struct safetensors_data st;
    st.num_model_files = num_model_files;
    st.index = index;
    st.model_files = model_files;
    st.headers = st_headers;
    st.have_index = have_index_file;


    //Load the one-off things (the embedding weights and final norm weights)
    model->embedding_vectors = load_weights_from_safetensors(st, "model.embed_tokens.weight");
    model->final_norm = load_weights_from_safetensors(st, "model.norm.weight");
    if (model->embedding_vectors == NULL || model->final_norm == NULL) {
        fail_flag = 1;
        goto fail;
    }

    //Load the model layers
    for (int i = 0; i < model->num_layers; i++) {
        
        //Get a layer from our array
        model_layer *layer = &model->layers[i];

        //Format weight names for this layer
        char prefix[50];
        snprintf(prefix, 50, "model.layers.%d", i);
        char *suffixes[11] = {                   //Le indicies (for convenience)
            ".input_layernorm.weight",           //0
            ".self_attn.q_proj.weight",          //1
            ".self_attn.k_proj.weight",          //2
            ".self_attn.v_proj.weight",          //3
            ".self_attn.q_norm.weight",          //4
            ".self_attn.k_norm.weight",          //5
            ".self_attn.o_proj.weight",          //6
            ".post_attention_layernorm.weight",  //7
            ".mlp.up_proj.weight",               //8
            ".mlp.gate_proj.weight",             //9
            ".mlp.down_proj.weight"              //10
        };
        char *names[11];
        for (int j = 0; j <= 10; j++) {
            names[j] = astrocat(prefix, suffixes[j]);
        }
        for (int j = 0; j <= 10; j++) {
            if (names[j] == NULL) {

                //We need to clean up our names[] here, because that isn't in the general cleanup
                for (int k = 0; k <= 10; k++) {
                    free(names[k]);
                }
                
                fail_flag = 1;
                goto fail;
            
            }
        }


        //Fill in all of the matrices for this layer
        //This... is an ugly textwall, but it works and I'm not screwing with it
        layer->input_norm = load_weights_from_safetensors(st, names[0]);   printf(".");
        layer->q = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[1]), Q_GROUP_SIZE);   printf(".");
        layer->k = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[2]), Q_GROUP_SIZE);   printf(".");
        layer->v = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[3]), Q_GROUP_SIZE);   printf(".");
        layer->q_norm = load_weights_from_safetensors(st, names[4]);   printf(".");
        layer->k_norm = load_weights_from_safetensors(st, names[5]);   printf(".");
        layer->o = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[6]), Q_GROUP_SIZE);   printf(".");
        layer->post_attention_norm = load_weights_from_safetensors(st, names[7]);   printf(".");
        layer->up_proj = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[8]), Q_GROUP_SIZE);   printf(".");
        layer->gate_proj = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[9]), Q_GROUP_SIZE);   printf(".");
        layer->down_proj = create_qmatrix_and_destroy(load_weights_from_safetensors(st, names[10]), Q_GROUP_SIZE);   printf(".");

        //Free all of the names since we're done with them
        for (int k = 0; k <= 10; k++) {
            free(names[k]);
        }

        //This looks ugly, I know, but I wanted the line to *not* be a mile long, soo... yeah
        if (layer->input_norm == NULL ||
        layer->q == NULL ||
        layer->k == NULL ||
        layer->v == NULL ||
        layer->q_norm == NULL ||
        layer->k_norm == NULL ||
        layer->o == NULL ||
        layer->post_attention_norm == NULL ||
        layer->up_proj == NULL ||
        layer->gate_proj == NULL ||
        layer->down_proj == NULL) {
            fail_flag = 1;
            goto fail;
        }

    }



    fail:
    //Clean up things we allocated, and exit
    //We jump here for failures too

    free(config_filename);
    free(model_filename);
    free(index_filename);

    for (int i = 0; i < num_model_files; i++) {
        if (model_files[i] != NULL) {
            fclose(model_files[i]);
        }
    }
    free(model_files);

    cJSON_Delete(index);

    if (st_headers != NULL) {
        for (int i = 0; i < num_model_files; i++) {
            cJSON_Delete(st_headers[i]);
        }
        free(st_headers);
    }


    //If someething bad happened, destroy the model struct too, and return NULL
    if (fail_flag) {

        //Destroy any and all allocated matrices for each layer
        for (int i = 0; i < model->num_layers; i++) {
            model_layer *layer = &model->layers[i];
            destroy_matrix(layer->input_norm);
            destroy_qmatrix(layer->q);
            destroy_qmatrix(layer->k);
            destroy_qmatrix(layer->v);
            destroy_matrix(layer->q_norm);
            destroy_matrix(layer->k_norm);
            destroy_qmatrix(layer->o);
            destroy_matrix(layer->post_attention_norm);
            destroy_qmatrix(layer->up_proj);
            destroy_qmatrix(layer->gate_proj);
            destroy_qmatrix(layer->down_proj);
        }
        free(model->layers);

        destroy_matrix(model->embedding_vectors);
        destroy_matrix(model->final_norm);

        free(model);

        printf("fail!\n");

        return NULL;

    }
    printf("done!\n");

    //Else, if nothing went wrong (whew!) return the loaded model (yay!)
    return model;

}












/*
================================================================================
                                 Inference engine
================================================================================
*/


//Little struct to pack logits/probabilities with their token IDs so we can
//sort the logits, and still know what token ID they correspond to later
typedef struct logit_pair logit_pair;
struct logit_pair {
    int id;
    float logit;
};



//Buffers and other junk we use for the inference computations, stored neatly in a persistient blob
//Note: Most of the temp buffer matrices are column vectors now that we're doing KV caching
struct inf_workspace {

    //Buffer to store our context tokens in
    //We don't really need to have token_buf, it's just really nice for debugging/testing
    int *token_buf;         //An array of token IDs
    int num_tokens;         //Current number of tokens in the buffer
    int max_tokens;         //The max number of tokens the array can hold (i.e. our context length)

    //Temporary matrices for the computations
    matrix *H, *H_buf;                      //Column vector for embedding vector and for between MHA and MLP, shape [hidden_dim, 1]

    matrix *Q;                              //Column vector for Q, computed from W_q * H.  Shape [head_dim * num_q, 1]
    matrix *attn_scores;                    //Attention scores column vector, size is [num_tokens, 1], but we only use the
                                            //first n elements when we have n tokens, and we trim the excess with mat_select()
    matrix *head_out_concat;                //The MHA output buffer (head outputs are stacked vertically)
    matrix *mlp_buf, *activation_values;    //MLP layer intermediate buffers
    matrix *logits;                         //A column vector to hold our output logits

    //Our KV cache
    //One matrix per model layer.  We slice up each matrix vertically to get our per-head matrices at each layer
    //We allocate these to the full size of [num_kv * head_dim, max_tokens], but we trim it to the current context length (num_tokens)
    //at runtime with mat_select() so we're only using what we need at the current inference step.  That way we save on heap churn.
    matrix **k_cache;
    matrix **v_cache;

    //Array of logit/ID pairs, so that we can reorder them and keep track of what's what
    //Same size as logits: model.vocab_size
    //This is for the sampler
    logit_pair *logits_buffer;

    //PRNG state for our xorshift function
    //also for the sampler
    uint64_t xorshift_state;

};



//Create an inference workspace based on the loaded model and the desired context length
//Returns an inference workspace object that must be destroyed later, or NULL on error
//TODO: write a destructor function if you ever get around to it
inf_workspace *create_inference_workspace(model *model, int num_tokens) {

    //Conveninece vars so I don't have to type as much
    const int hidden_dim = model->hidden_dim;
    const int head_dim = model->head_dim;
    const int num_q = model->num_q;
    const int num_kv = model->num_kv;
    const int mlp_dim = model->mlp_dim;
    const int num_layers = model->num_layers;
    const int q_stacked_dim = head_dim * num_q;
    const int kv_stacked_dim = head_dim * num_kv;


    //Allocate the workspace
    inf_workspace *w = malloc(sizeof(inf_workspace));
    if (w == NULL) {
        return NULL;
    }

    //Init parameters
    w->max_tokens = num_tokens;
    w->num_tokens = 0;
    w->xorshift_state = time(NULL);   //Seed our PRNG from the current unix time


    //Allocate our various one-off buffers
    w->token_buf = malloc(sizeof(int) * num_tokens);

    w->H =     create_matrix(hidden_dim, 1);
    w->H_buf = create_matrix(hidden_dim, 1);

    w->Q = create_matrix(q_stacked_dim, 1);
    w->attn_scores = create_matrix(num_tokens, 1);

    w->head_out_concat = create_matrix(q_stacked_dim, 1);

    w->mlp_buf = create_matrix(mlp_dim, 1);
    w->activation_values = create_matrix(mlp_dim, 1);

    w->logits = create_matrix(model->embedding_vectors->rows, 1);
    w->logits_buffer = malloc(sizeof(logit_pair) * model->embedding_vectors->rows);


    //Boolean.  If true, we failed to allocate our KV caches and we want to free everything and bail
    uint8_t fail_flag = 0;

    //Allocate our KV cache pointer arrays
    w->k_cache = malloc(sizeof(matrix *) * num_layers);
    w->v_cache = malloc(sizeof(matrix *) * num_layers);
    if (w->k_cache == NULL || w->v_cache == NULL) {
        free(w->k_cache);
        free(w->v_cache);
        fail_flag = 1;
    }

    //If we didn't fail to allocate the pointer arrays, try to allocate all of the matrices for the KV cache
    else {

        for (int i = 0; i < num_layers; i++) {
            w->k_cache[i] = create_matrix(kv_stacked_dim, num_tokens);
            w->v_cache[i] = create_matrix(kv_stacked_dim, num_tokens);
        }

        //Look through and see if anything failed, and if it did, clean up and set fail flag
        for (int i = 0; i < num_layers; i++) {
            if (w->k_cache[i] == NULL || w->v_cache[i] == NULL) {

                for (int i = 0; i < num_layers; i++) {
                    destroy_matrix(w->k_cache[i]);
                    destroy_matrix(w->v_cache[i]);
                }

                free(w->k_cache);
                free(w->v_cache);

                fail_flag = 1;

                break;

            }
        }

    }



    //Did anything fail?
    if (w->token_buf == NULL ||
    w->H == NULL ||
    w->H_buf == NULL ||
    w->Q == NULL ||
    w->attn_scores == NULL ||
    w->head_out_concat == NULL ||
    w->mlp_buf == NULL ||
    w->activation_values == NULL ||
    w->logits == NULL ||
    w->logits_buffer == NULL ||
    fail_flag) {
        free(w->token_buf);       
        destroy_matrix(w->H);
        destroy_matrix(w->H_buf);
        destroy_matrix(w->Q);
        destroy_matrix(w->attn_scores);
        destroy_matrix(w->head_out_concat);
        destroy_matrix(w->mlp_buf);
        destroy_matrix(w->activation_values);
        destroy_matrix(w->logits);
        free(w->logits_buffer);
        free(w);
        return NULL;
    }

    return w;

}




//Comparison function for qsort()
//We want to sort the items in descending order, that is, the largest values
//are at the start of the array and the smallest ones are at the end.
//Also, we intentionally crap out on Infinity/NaN or whatever other IEEE 754 weirdness that could
//cause a value to be neither less than, greater than, or equal to another value.
//It shouldn't even be possible to see that kind of junk here, and I want it to explode loudly
//if any of that somehow winds up in the logits, rather than silently produce downstream weirdness
int compare_logits(const void *p1, const void *p2) {
    logit_pair *a = (logit_pair *) p1;
    logit_pair *b = (logit_pair *) p2;
    if (a->logit > b->logit) {
        return -1;
    }
    if (a->logit == b->logit) {
        return 0;
    }
    if (a->logit < b->logit) {
        return 1;
    }
    assert(0);
}


//Sample the logits based on the parameters provided with the model, and select a new token
//Note: We clobber the logits matrix, so store a copy if you need to keep the originals
//TODO: Comment this code better because it's kind of terse as is
int sample_logits(model *m, inf_workspace *w, matrix *logits) {

    assert(logits->cols == 1);

    //Apply temperature to the logits
    mat_mul_scalar(logits, 1.0f / m->temperature);


    //Apply repitition penalty

    //Make sure we don't try to look back beyond the start of the token buffer, because that would be silly
    int start_idx;
    if (w->num_tokens > m->penalty_window) {
        start_idx = w->num_tokens - m->penalty_window;
    } else {
        start_idx = 0;
    }

    //Go through the buffer and apply the penalties
    for (int i = start_idx; i < w->num_tokens; i++) {

        float *logit = mat_rowcol(logits, w->token_buf[i], 0);

        //Yeah, I know these bounds miss zero
        //We don't have to do anything if it's zero anyway
        if (*logit > 0) {
            *logit /= m->rep_penalty;
        }
        if (*logit < 0) {
            *logit *= m->rep_penalty;
        }

    }


    //Assemble our logits into the logit buffer
    for (int i = 0; i < logits->rows; i++) {
        w->logits_buffer[i].logit = *mat_rowcol(logits, i, 0);
        w->logits_buffer[i].id = i;
    }

    //Sort!
    //TODO: sorting all logits is silly and slow; replace with a proper top-k selection algorithm at some point
    qsort(w->logits_buffer, logits->rows, sizeof(logit_pair), compare_logits);


    //If we get here an the top-k is something ridiculous, clip it to vocab_size
    if (m->top_k > m->vocab_size) {
        m->top_k = m->vocab_size;
    }


    //Copy the top k logits back into a column vector
    //We can reuse some space in the logits vector because we don't need its contents anymore, so let's do that
    //Note: Don't forget about the logit_buf!  We'll refer to it at the end to figure out what token we actually want to pick.
    matrix kept_logits = mat_select(logits, m->top_k, 1, 0, 0);
    for (int i = 0; i < m->top_k; i++) {
        *mat_rowcol(&kept_logits, i, 0) = w->logits_buffer[i].logit;
    }


    //Softmax our top k logits
    column_vector_softmax(&kept_logits);


    //Now, do the top-p sampling
    double mass = 0;
    int i;   //Declare here, because we need to know where we stopped
    for (i = 0; (mass < m->top_p) && (i < m->top_k); i++) {
        mass += *mat_rowcol(&kept_logits, i, 0);
    }

    //Make sure we at least keep *one*
    if (i == 0) {
        i++;
    }

    //Discard the top-p tail
    //TODO: you don't have to use a temporary here... why *did* you use a temporary here?
    matrix temp = kept_logits;
    kept_logits = mat_select(&temp, i, 1, 0, 0);


    //Normalize the remaining probabilities into a proper distribution
    column_vector_probnorm(&kept_logits);


    //Do the min-p sampling by walking backard through the values and finding the first one that doesn't get clipped by min-p
    //TODO: What the heck does this actually do?  Not super important because it's basically disabled by the sampling parameters
    //      by default but uhh... what even is this?
    double p = *mat_rowcol(&kept_logits, 0, 0) * m->min_p;
    for (i = kept_logits.rows - 1; (*mat_rowcol(&kept_logits, i, 0) < p) && (i > 0); i--) {}
    i++;        //Step forward one, because i will be one too far back after the loop ends
    temp = kept_logits;
    kept_logits = mat_select(&temp, i, 1, 0, 0);


    //Normalize our kept probabilities again
    column_vector_probnorm(&kept_logits);



    //Generate a high-quality random number between 0 and 1
    uint64_t random_int = xorshift64(&w->xorshift_state);
    double random_double = ((double) random_int) / ((double) 0xFFFFFFFFFFFFFFFF);

    //Lazily clamp to sane bounds rather than getting the numerics right in the first place
    if (random_double > 0.9999999999) {
        random_double = 0.9999999999;
    }
    if (random_double < 0.0000000001) {
        random_double = 0.0000000001;
    }



    //Select a logit!
    mass = 0;
    i = 0;
    while (i < kept_logits.rows && mass < random_double) {
        mass += *mat_rowcol(&kept_logits, i, 0);
        i++;
    }
    i--;   //Step back one, because after the loop terminates, we're pointing one too far forward

    //And we use the logit buffer again here, because we need to figure out what token ID to return
    return w->logits_buffer[i].id;

}








//Given a model, an inference workspace, and a new token, update our KV caches, and if desired, output a new token
//If we don't have any more space in the context, we return -1
//Else, if we are not asked to generate a new token, we return 0
//Else, we return the new token ID (which could be any token ID, including 0)
int process_inference_for_token(model *model, inf_workspace *w, int token, uint8_t generate_token) {

    //Conveninece vars so I don't have to type as much
    const int hidden_dim = model->hidden_dim;
    const int head_dim = model->head_dim;
    const int num_q = model->num_q;
    const int num_kv = model->num_kv;
    const int mlp_dim = model->mlp_dim;
    const int num_layers = model->num_layers;
    const int q_stacked_dim = head_dim * num_q;
    const int kv_stacked_dim = head_dim * num_kv;


    //First, do we have space for this token?
    if (w->num_tokens == w->max_tokens) {
        return -1;  //Womp womp, buffer full
    }

    //If we do, add it to the buffer
    w->num_tokens++;
    w->token_buf[w->num_tokens - 1] = token;




    //Step 0: Get our embedding vector for this token
    mat_transpose(model->embedding_vectors);
    matrix embed_vec = mat_select(model->embedding_vectors, hidden_dim, 1, 0, token);
    matcpy(w->H, &embed_vec);
    mat_transpose(model->embedding_vectors);



    //For each layer of the model
    for (int layer_num = 0; layer_num < num_layers; layer_num++) {


        //Get a layer and KV cache
        model_layer *layer = &model->layers[layer_num];
        matrix k_cache = mat_select(w->k_cache[layer_num], kv_stacked_dim, w->num_tokens, 0, 0);
        matrix v_cache = mat_select(w->v_cache[layer_num], kv_stacked_dim, w->num_tokens, 0, 0);


        //Step 1: RMSNorm H into H_buf
        matcpy(w->H_buf, w->H);   //Copy for residual
        column_vector_rmsnorm(w->H_buf, layer->input_norm, model->rms_epsilon);


        //Note:
        //Steps 2 and 3 just deal with column vectors; Q is a column vector
        //and we're just populating the latest column in the KV cache matrices

        //Step 2: QKV projections
        qmat_mul_mat(layer->q, w->H_buf, w->Q);
        matrix k_col = mat_select(&k_cache, kv_stacked_dim, 1, 0, w->num_tokens-1);
        qmat_mul_mat(layer->k, w->H_buf, &k_col);
        matrix v_col = mat_select(&v_cache, kv_stacked_dim, 1, 0, w->num_tokens-1);
        qmat_mul_mat(layer->v, w->H_buf, &v_col);



        //Step 3: QK norm and RoPE

        //Do the Q heads
        for (int head = 0; head < num_q; head++) {
            matrix head_slice = mat_select(w->Q, head_dim, 1, head_dim * head, 0);
            column_vector_rmsnorm(&head_slice, layer->q_norm, model->rms_epsilon);
            matrix_rope_twist(&head_slice, w->num_tokens-1, model->rope_theta);
        }

        //And now the K heads
        for (int head = 0; head < num_kv; head++) {
            matrix head_slice = mat_select(&k_col, head_dim, 1, head_dim * head, 0);
            column_vector_rmsnorm(&head_slice, layer->k_norm, model->rms_epsilon);
            matrix_rope_twist(&head_slice, w->num_tokens-1, model->rope_theta);
        }


        //Step 4: MHA
        for (int head_num = 0; head_num < num_q; head_num++) {

            //Step 4a: Get our per-head slices of things
            const int kv_head_num = (head_num * num_kv) / num_q;
            matrix q_head = mat_select(w->Q, head_dim, 1, head_dim * head_num, 0);
            matrix k_head = mat_select(&k_cache, head_dim, w->num_tokens, head_dim * kv_head_num, 0);
            matrix v_head = mat_select(&v_cache, head_dim, w->num_tokens, head_dim * kv_head_num, 0);
            matrix attn_scores = mat_select(w->attn_scores, w->num_tokens, 1, 0, 0);
            matrix head_out = mat_select(w->head_out_concat, head_dim, 1, head_dim * head_num, 0);

            //Step 4b: Compute attention scores
            mat_transpose(&k_head);                                 //Transpose K so we can do K^T * Q
            mat_mul_mat(&k_head, &q_head, &attn_scores);            //Do K^T * Q
            mat_mul_scalar(&attn_scores, 1.0f / sqrtf(head_dim));   //Divide by sqrt(head_dim)
            column_vector_softmax(&attn_scores);                    //Softmax

            //Step 4c: Compute head output
            mat_mul_mat(&v_head, &attn_scores, &head_out);

        }


        //Step 5: Project MHA output back into hidden_dim space
        qmat_mul_mat(layer->o, w->head_out_concat, w->H_buf);

        //Step 6: Add residual
        mat_add_mat(w->H, w->H_buf);
        matcpy(w->H_buf, w->H);        //Keep an extra copy for the post-MLP residual

        //Step 7: Normalize post-MHA and pre-MLP
        column_vector_rmsnorm(w->H_buf, layer->post_attention_norm, model->rms_epsilon);

        //Step 8: Project up into MLP space
        qmat_mul_mat(layer->up_proj, w->H_buf, w->mlp_buf);

        //Step 9: Get activation weights
        qmat_mul_mat(layer->gate_proj, w->H_buf, w->activation_values);
        int activation_elements = w->activation_values->rows * w->activation_values->cols;
        for (int i = 0; i < activation_elements; i++) {
            *mat_elem(w->activation_values, i) = swish(*mat_elem(w->activation_values, i));
        }

        //Step 10: Apply activation weights
        mat_mul_mat_elementwise(w->mlp_buf, w->activation_values);

        //Step 11: Project back down into hidden_dim space
        qmat_mul_mat(layer->down_proj, w->mlp_buf, w->H_buf);

        //Step 12: Add residual
        mat_add_mat(w->H, w->H_buf);

        //Layer complete!  Do the next one now.

    }


    //If we don't want to generate a new token, stop here, as we've updated
    //our KV caches already so we've done everything we need to do
    if (!generate_token) {
        return 0;
    }


    //Step 12: Final normalization
    column_vector_rmsnorm(w->H, model->final_norm, model->rms_epsilon);

    //Step 13: Multiply by embedding matrix to get logits
    mat_mul_mat(model->embedding_vectors, w->H, w->logits);


    //Step 14: Touch the logits, taste the logits
    //...oh yeah and select an output token too
    int output_token = sample_logits(model, w, w->logits);



    return output_token;

}











//Some terminal maniuplation code inherited from an older project

#include <termios.h>

//Original settings to restore on exit
struct termios termios_org;

//Callback for atexit()
void reset_term(void) {
  tcsetattr(STDIN_FILENO, TCSAFLUSH, &termios_org);
}

//Manipulate terminal settings to enable raw mode and disable local echo
//also setup funtion with atexit to restore previous settings
void term_rawmode(void) {

  tcgetattr(STDIN_FILENO, &termios_org);
  struct termios termios_new = termios_org;
  termios_new.c_lflag &= ~(ECHO | ICANON);
  tcsetattr(STDIN_FILENO, TCSAFLUSH, &termios_new);

  //Setup function to restore previous terminal settings upon exit
  atexit(reset_term);

}









/*
int main(int argc, char **argv) {

    if (argc < 3) {
        printf("Please specify model dir and prompt\n");
        return 0;
    }

    term_rawmode();
    setbuf(stdout, NULL);    //Prevent stupid output buffering

    //Define some strings
    char *tokenizer_filename = astrocat(argv[1], TOKENIZER_FILENAME);
    //char test_string[] = "Hello, there!\nThis is a test string for testing the tokenizer.\n\n";
    // const unsigned char *test_string =
    //     "Hello, world!\n"
    //     "This\tis\ta\ttokenizer\tstress\ttest.\n"
    //     "Numbers: 1234567890, 3.14159, -42, 0xDEADBEEF.\n"
    //     "MixedCaseWordsAndUPPERCASEandlowercase\n"
    //     "Random gibberish: asdfghjklqwertyuiopzxcvbnm\n"
    //     "Weird symbols: !@#$%^&*()_+-=[]{}|;:',.<>/?`~\n"
    //     "Quotes: \"double\" and 'single'.\n"
    //     "Backslashes: C:\\Program Files\\MyApp\\bin\n"
    //     "Unicode fun: café, naïve, résumé, jalapeño\n"
    //     "Emoji: 😀😂🔥💯🚀🌍🐍\n"
    //     "Chinese: 汉字漢字测试\n"
    //     "Japanese: こんにちは世界\n"
    //     "Korean: 안녕하세요 세계\n"
    //     "Arabic: مرحبا بالعالم\n"
    //     "Hebrew: שלום עולם\n"
    //     "Combining diacritics: áëĩōů\n"
    //     "Long run of same char: aaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
    //     "Edge cases: '' \"\" \\\n"
    //     "Control chars: \n \t \r \b \f \v (escaped, safe to paste)\n"
    //     "End of stress test!\n";
    //char *test_string = argv[1];
    unsigned char *prompt_string = argv[2];


    //Open the tokenizer file
    FILE *file = fopen(tokenizer_filename, "r");
    if (file == NULL) {
        printf("Failed to open\n");
        return 1;
    }

    //Get filesize
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);

    //Allocate memory and read in file
    char *json_buffer = (char *) malloc(sizeof(char) * size);
    if (fread(json_buffer, size, 1, file) != 1) {
        printf("Failed to read file\n");
    }

    //Close it because we're done
    fclose(file);

    //Parse JSON
    cJSON *json = cJSON_ParseWithLength(json_buffer, size);

    //Get the vocab, and its size
    cJSON *model_json = cJSON_GetObjectItemCaseSensitive(json, "model");
    cJSON *vocab = cJSON_GetObjectItemCaseSensitive(model_json, "vocab");
    int vocab_size = cJSON_GetArraySize(vocab);

    //Allocate an array of string pointers and init all to NULL
    char **vocab_strings = (char **) malloc(sizeof(char *) * vocab_size);
    for (int i = 0; i < vocab_size; i++) {
        vocab_strings[i] = NULL;
    }

    //Run through the vocab elements, and get all of the strings
    cJSON *vocab_element = NULL;
    cJSON_ArrayForEach(vocab_element, vocab) {
        vocab_strings[vocab_element->valueint] = vocab_element->string;
    }

    //Create the byte -> token table from the vocab
    int *byte_to_token = create_byte_to_token_table(vocab_strings, vocab_size);
    if (byte_to_token == NULL) {
        printf("byte -> token table creation failed!\n");
        return 1;
    }


    //Get the merges list, and parse it into our own format, and print it out
    struct merge_rules *merges = create_merge_rules_struct(cJSON_GetObjectItemCaseSensitive(model_json, "merges"), vocab_strings, vocab_size);
    if (merges == NULL) {
        printf("merge load failed!\n");
        return 1;
    }
    // for (int i = 0; i < vocab_size; i++) {
    //     for (int j = 0; j < merges->sizes[i]; j++) {
    //         printf("%d %d %d\n", i, merges->rules[i][j*2], merges->rules[i][(j*2)+1]);
    //     }
    // }



    //Tokenize our input string
    int num_tokens = 0;
    while (prompt_string[num_tokens] != '\0') {
        num_tokens++;
    }
    int *token_buf = (int *) malloc(sizeof(int) * num_tokens);
    for (int i = 0; i < num_tokens; i++) {
        token_buf[i] = byte_to_token[prompt_string[i]];
    }


    //Merge it!
    num_tokens = merge_tokens(token_buf, num_tokens, merges);

    for (int i = 0; i < num_tokens; i++) {
        printf("%d: '%s'\n", token_buf[i], vocab_strings[token_buf[i]]);
    }

    printf("\n\n\n\n\n");



    /*
    The prompt tokens are:
    151644: <|im_start|>
    872: "user"
    198: "Ċ"
        9707: "Hello"
        11: ","
        879: "Ġwho"
        525: "Ġare"
        498: "Ġyou"
        30: "?"
    151645: <|im_end|>
    198: "Ċ"
    151644: <|im_start|>
    77091: "assistant"
    198: "Ċ"
    151667: <think>
    271: "ĊĊ"
    151668: </think>
    271: "ĊĊ"
    

    int prompt_len = 18;
    int prompt_tokens[18] = {151644, 872, 198, 9707, 11, 879, 525, 498, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};

    model *m = load_model_from_dir(argv[1]);
    if (m == NULL) {
        printf("Failed to load model!\n")
        return 0;
    }
    inf_workspace *w = create_inference_workspace(loaded_model, 1000);
    if (w == NULL) {
        printf("Failed to allocate memory for context!\n");
    }

    //Set the default sampling parameters
    loaded_model->temperature = 1.1;
    loaded_model->top_p = 0.95;
    loaded_model->min_p = 0.00;
    loaded_model->top_k = 50;
    loaded_model->rep_penalty = 1.1;
    loaded_model->penalty_window = 128;




















    for (int i = 0; i < prompt_len - 1; i++) {
        process_inference_for_token(loaded_model, w, prompt_tokens[i], 0);
    }

    int token = prompt_tokens[prompt_len-1];
    while (token != -1 && token != loaded_model->stop_token) {
        token = process_inference_for_token(loaded_model, w, token, 1);
        if (token >= 0 && vocab_strings[token] != NULL) {
            printf("%d: '%s'\n", token, vocab_strings[token]);
        } else {
            printf("%d: <unprintable>\n", token);
        }
    }









}
*/








//Test code for quantized matrices

/*
#include <time.h>
int main() {

    srand(time(NULL));

    float init_data[25];

    for (int i = 0; i <= 24; i++) {
        init_data[i] = (float)rand() / ((float)RAND_MAX + 1.0f);
    }

    matrix *fmat = create_matrix(5, 5);

    for (int i = 0; i <= 24; i++) {
        *mat_elem(fmat, i) = init_data[i];
    }

    print_matrix(fmat);
    printf("\n");

    matrix *identity = create_matrix(5, 5);
    for (int i = 0; i <= 4; i++) {
        *mat_rowcol(identity, i, i) = 1;
    }

    print_matrix(identity);
    printf("\n");

    q_matrix *quant = create_qmatrix(fmat, 5);

    matrix *output = NULL;
    qmat_mul_mat(quant, identity, output);

    print_matrix(output);
    printf("\n");

    mat_mul_scalar(output, -1);
    mat_add_mat(output, fmat);

    print_matrix(output);

    for (int i = 0; i <= 4; i++) {
        printf("start/step: %f\t%f\n", quant->start[i], quant->step[i]);
    }

    float max_error = 0;
    for (int i = 0; i <= 24; i++) {
        float element = *mat_elem(output, i);
        if (element < 0) {
            element *= -1;
        }
        if (element > max_error) {
            max_error = element;
        }
    }

    printf("max error: %f\n", max_error);


}
*/

















//Note:  This is some old code I wrote quite a while ago for a different project
//       I just ^C^V'd it here because I wanted to use it instead of using a library

//FIXME: This has an out-of-bounds memory access bug somewhere that needs to be fixed!
//       I wrote this a very long time ago, and didn't know it had this bug until I tried compiling
//       with sanitization.  Soo... yeah, probably should replace with readline or similar.

//Handle CLI input
//Takes in line buffer, size of said buffer, and a prompt string
//Returns command string in said buffer, without trailing newline
//Note: requires terminal to already be in raw mode with local echo disabled
//in order to work and display everything properly
//Pass NULL for **history to disable command history, histsize will be ignored
void handleCLI(char linebuf[], int lbsize, char *prompt, char **history, int histsize) {

    int ptr = 0, chars_entered = 0, histptr = 0;

    fputs(prompt, stdout);
    linebuf[0] = '\0';
    while (1) {

        char c;
        while ((c = getchar()) == EOF) {}

        //If the user hit enter
        if (c == '\n') {
            putchar('\n');

            if (history != NULL) {
                if (strlen(linebuf) > 0) {
                    for (int i = histsize - 2; i >= 1; i--) {
                        memcpy(history[i+1], history[i], lbsize);
                    }
                    memcpy(history[1], linebuf, lbsize);
                }
            }

            break;
        }

        //If an escape sequence is encountered (arrow keys)
        else if (c == '\e') {
            while ((c = getchar()) == EOF) {}
            if (c == '[') {

                while ((c = getchar()) == EOF) {}

                switch (c) {
                case 'C':
                    if (linebuf[ptr] != '\0') {
                        ptr++;
                        printf("\e[C");
                    }
                    break;
                case 'D':
                    if (ptr > 0) {
                        ptr--;
                        printf("\e[D");
                    }
                    break;

                case 'A':
                    if (history == NULL)
                        break;
                    if (histptr < histsize - 1 && strlen(history[histptr+1]) > 0) {

                        if (histptr == 0)
                            memcpy(history[0], linebuf, lbsize);

                        histptr++;
                        memcpy(linebuf, history[histptr], lbsize);

                        printf("\e[2K\e[1G%s%s", prompt, linebuf);
                        chars_entered = ptr = strlen(linebuf);

                    }
                    break;

                case 'B':
                    if (history == NULL)
                        break;
                    if (histptr > 0) {

                        histptr--;
                        memcpy(linebuf, history[histptr], lbsize);

                        printf("\e[2K\e[1G%s%s", prompt, linebuf);
                        chars_entered = ptr = strlen(linebuf);

                    }
                    break;
                }
            }

            else {
                ungetc(c, stdin);
            }
        }

        //If the user typed a printing character (and there is space in the command buffer)
        else if (isprint(c) && chars_entered < (lbsize - 1)) {

            for (int i = lbsize - 1; i >= ptr; i--) {
                linebuf[i] = linebuf[i-1];
            }

            linebuf[ptr] = c;
            ptr++;
            chars_entered++;

            fputs("\e[K", stdout);

            int i = ptr - 1, numchars = 0;
            while (linebuf[i] != '\0') {
                fputc(linebuf[i++], stdout);
                numchars++;
            }

            numchars--;
            if (numchars > 0) {
                printf("\e[%dD", numchars);
            }
        }

        //If the user typed backspace (and the cursor isn't at the beginning of the line)
        else if (c == 127 && ptr > 0) {

            for (int i = ptr; i <= lbsize; i++) {
                linebuf[i-1] = linebuf[i];
            }

            ptr--;
            chars_entered--;

            fputs("\e[D\e[K", stdout);

            int i = ptr, numchars = 0;
            while (linebuf[i] != '\0') {
                fputc(linebuf[i++], stdout);
                numchars++;
            }

            if (numchars > 0) {
                printf("\e[%dD", numchars);
            }
        }

    }
}






//Print out the helptext
//Takes argv[0] as an argument to properly show the usage line
void print_help(char *progname) {

    printf("Usage: %s [options] <model dir>\n", progname);

    printf("\nOptions must come before the model dir\n");

    printf("\nGeneral options:\n");
    printf("    -h  --help   - Show this text\n");
    printf("    -c <int>     - Set context length in tokens\n");

    printf("\nSampler parameter overrides:\n");
    printf("    -T <float>   - Set temperature\n");
    printf("    -P <float>   - Set top-p\n");
    printf("    -p <float>   - Set min-p\n");
    printf("    -k <int>     - Set top-k\n");
    printf("    -r <float>   - Set repetition penalty multiplier\n");
    printf("    -w <int>     - Set repetition penalty window length\n");
    printf("    -s <int>     - Set RNG seed manually for reproducible outputs\n");

    printf("\nThe following commands are available from the chat prompt:\n");
    printf("/clear  - Clear the context and start over\n");
    printf("/free   - Show the remaining free space in the context\n");
    printf("/dumpcx - Dump all tokens currently in context (for testing/debugging)\n");
    printf("/params - Print the current sampler parameters\n");
    
}



//Print out the sampler parameters in the given model
void print_sampler_parameters(model *m) {

    printf("Sampler parameters:\n");
    printf("temp:   %f\n", m->temperature);
    printf("top-k:  %d\n", m->top_k);
    printf("top-p:  %f\n", m->top_p);
    printf("min-p:  %f\n", m->min_p);
    printf("rep-penalty:  %f\n", m->rep_penalty);
    printf("rep-window:   %d\n", m->penalty_window);

}







//A couple of quick-n-dirty validation functions so we can check numeric inputs
//I decided to do these as FSMs because it was easier on my brain

//Check if the given string is a valid floating-point number
//Return 1/true if so, return 0/false if it's not valid
uint8_t is_valid_float(char *str) {

    int len = strlen(str);
    
    if (len == 0) {
        return 0;
    }

    int ptr = 0;
    uint8_t have_decimal_point = 0;
    uint8_t have_minus_sign = 0;

    while (ptr < len) {
        char c = str[ptr];

        //If at the start, we're allowed to have a digit or a minus sign
        //but we may only have a minus sign if the number is longer than 1 character
        if (ptr == 0) {
            if ((c != '-' && !isdigit(c)) || (c == '-' && len == 1)) {
                return 0;
            }
            if (c == '-') {
                have_minus_sign = 1;
            }
        }


        else {

            //The float is malformed if we have more than one decimal point,
            //or the decimal point is at the end of the number,
            //or if the decimal point is immediately after a minus sign
            if (c == '.') {
                if (have_decimal_point || ptr == (len-1) || (have_minus_sign && ptr == 1)) {
                    return 0;
                }
                have_decimal_point = 1;
            }

            //All non-minus-sign, and non-decimal-point character must be digits
            else if (!isdigit(c)) {
                return 0;
            }

        }

        ptr++;

    }

    return 1;

}



//Check if the given string is a valid integer
//Return 1/true if so, return 0/false if it's not valid
uint8_t is_valid_int(char *str) {

    int len = strlen(str);
    
    if (len == 0) {
        return 0;
    }


    int ptr = 0;

    while (ptr < len) {
        char c = str[ptr];

        if (ptr == 0) {
            if ((c != '-' && !isdigit(c)) || (c == '-' && len == 1)) {
                return 0;
            }
        }

        else {
            if (!isdigit(c)) {
                return 0;
            }
        }

        ptr++;

    }

    return 1;

}











//Ok, enough testing mains, time to write a proper one!
int main(int argc, char **argv) {



    //If we got nothin', print helptext
    if (argc < 2) {
        print_help(argv[0]);
        return 0;
    }

    //Check for --help explicitly because I don't want to include getopt_long()
    //as a dependency and this is the one long option that I care about
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            return 0;            
        }
    }


    //First, define all of the available knobs that we expose to the CLI and set their defaults
    
    //Sampler parameters
    float temperature = 0.7;    // -T
    float top_p = 0.8;          // -P
    float min_p = 0;            // -p
    int top_k = 20;             // -k
    float rep_penalty = 1.1;    // -r
    int penalty_window = 128;   // -w
    int context_length = 2000;  // -c

    long int seed = -1;   //Guard value; unless this gets overwritten with a positive value from
                          //the CLI, PRNG is seeded from time(NULL) when we allocate the inf_workspace



    //Now parse arguments
    extern char *optarg;
    extern int optind;
    extern int optopt;
    extern int opterr; opterr = 0;   //SHUT
    int option;
    while ((option = getopt(argc, argv, "hT:P:p:k:r:w:s:c:")) != -1) {


        //getopt() returns '?' for unknown options
        if (option == '?') {
            printf("Unknown option '-%c', please try --help\n", optopt);
            return 0;
        }

        //Print helptext
        if (option == 'h') {
            print_help(argv[0]);
            return 0;
        }



        //If it's a float parameter, validate the float
        if (strchr("TPpr", option) != NULL) {
            if (!is_valid_float(optarg)) {
                printf("-%c: '%s' is not a valid floating-point number!\n", option, optarg);
                return 0;
            }
        }

        //If it's an integer parameter, validate the int
        if (strchr("kwsc", option) != NULL) {
            if (!is_valid_int(optarg)) {
                printf("-%c: '%s' is not a valid integer!\n", option, optarg);
                return 0;
            }
        }




        //TODO: Consider reducing all of this boilerplate with a bunch of complicated arrays
        //of pointers to all of the various parameters and the bounds as well so /we can
        //just iterate over everything generically instead of having this switch mess
        //This should work for now though

        //Handle assignment and bounds checking
        switch (option) {

            //Little macro to print an "out-of-range" message and die
            //Oh, the things I do to reduce boilerplate
            #define range_err printf("-%c: value out of range!\n",option);return 0

            case 'T':
                temperature = atof(optarg);
                if (temperature < 0) {
                    range_err;
                }
                break;

            case 'P':
                top_p = atof(optarg);
                if (top_p < 0 || top_p > 1) {
                    range_err;
                }
                break;

            case 'p':
                min_p = atof(optarg);
                if (min_p < 0 || min_p > 1) {
                    range_err;
                }
                break;

            case 'r':
                rep_penalty = atof(optarg);
                if (rep_penalty <= 0) {
                    range_err;
                }
                break;

            case 'k':
                top_k = atoi(optarg);
                if (top_k <= 1) {
                    range_err;
                }
                break;

            case 'w':
                penalty_window = atoi(optarg);
                if (penalty_window < 1) {
                    range_err;
                }
                break;

            case 's':
                seed = atol(optarg);
                if (seed < 1) {
                    range_err;
                }
                break;

            case 'c':
                context_length = atoi(optarg);
                if (context_length < 5) {
                    range_err;
                }
                break;

            //Begone, foul abomination!
            #undef range_err

        }


    }



    //Make sure the user actually provided a model dir
    //not doing so immediately segfaults lol
    if (argv[optind] == NULL) {
        printf("No model dir!\nTry --help\n");
        return 0;
    }





    //Remove some stupid default terminal behavior (disable local echo, cooked mode, and output buffering)
    term_rawmode();
    setbuf(stdout, NULL);


    //Get the path to the model to load
    //It *must* have a trailing slash (because load_model_from_dir() assumes it does), so we add it if needed
    char *model_dir = argv[optind];
    if (model_dir[strlen(model_dir) - 1] != '/') {
        model_dir = astrocat(model_dir, "/");
        if (model_dir == NULL) {
            printf("Malloc failed!\n");
            return 0;
        }
    }


    //Load config and main model from disk and create inference workspace
    //These are the only one-letter variables you need to remember, don't worry :)
    printf("Loading model weights...");
    model *m = load_model_from_dir(model_dir);
    if (m == NULL) {
        printf("\nFailed to load model!\n");
        if (my_errno == ENOENT) {
            printf("There does not appear to be any model in the given dir\n");
        }
        return 0;
    }

    inf_workspace *w = create_inference_workspace(m, context_length);
    if (w == NULL) {
        printf("Failed to allocate memory for context!\n");
    }

    //Set the sampling parameters
    m->temperature = temperature;
    m->top_p = top_p;
    m->min_p = min_p;
    m->top_k = top_k;
    m->rep_penalty = rep_penalty;
    m->penalty_window = penalty_window;


    //If requested, set the PRNG seed
    if (seed != -1) {
        w->xorshift_state = seed;
    }

    //Do a quick printout of the params before starting the chat loop
    print_sampler_parameters(m);







    //TODO:
    //This whole block of tokenizer loader code REALLY needs to be refactored into
    //its own function, but I'm too lazy to do it right now
    //Do note that it relies on the vocab size **as loaded from config.json**
    //so it must come after the main model load (load_model_from_dir())


    //Get filepath for the tokenizer file
    char *tokenizer_filename = astrocat(model_dir, TOKENIZER_FILENAME);
    if (tokenizer_filename == NULL) {
        printf("Malloc failed!\n");
        return 0;
    }

    //Read in the tokenizer
    cJSON *tokenizer_json = parse_json_file(tokenizer_filename);
    if (tokenizer_json == NULL) {
        printf("Unable to load tokenizer.json!\n");
        return 0;
    }

    //Get the vocab JSON
    cJSON *tokenizer_model_json = cJSON_GetObjectItemCaseSensitive(tokenizer_json, "model");
    cJSON *vocab_json = cJSON_GetObjectItemCaseSensitive(tokenizer_model_json, "vocab");

    //Allocate an array of string pointers and init all to NULL
    char **vocab_strings = (char **) malloc(sizeof(char *) * m->vocab_size);
    for (int i = 0; i < m->vocab_size; i++) {
        vocab_strings[i] = NULL;
    }

    //Run through the vocab elements, and get all of the strings
    //TODO: Duplicate the strings instead of just inheriting them from the cJSON
    cJSON *vocab_element = NULL;
    cJSON_ArrayForEach(vocab_element, vocab_json) {
        vocab_strings[vocab_element->valueint] = vocab_element->string;
    }

    //Create the byte -> token table from the vocab
    int *byte_to_token = create_byte_to_token_table(vocab_strings, m->vocab_size);
    if (byte_to_token == NULL) {
        printf("Byte -> token table creation failed!\n");
        return 1;
    }


    //Get the merges list, and parse it into our own format
    struct merge_rules *merges = create_merge_rules_struct(cJSON_GetObjectItemCaseSensitive(tokenizer_model_json, "merges"), vocab_strings, m->vocab_size);
    if (merges == NULL) {
        printf("Merge load failed!\n");
        return 1;
    }






    //Get a buffer for typed input
    char *linebuf = malloc(sizeof(char) * INPUT_BUFFER_SIZE);
    if (linebuf == NULL) {
        printf("Failed to allocate input buffer!\n");
    }






    //Prompt templating!
    //Basically, we break the prompt up into different arrays of tokens, and we have an array of these 
    //arrays.  This makes it so that we can insert/remove different snippets of tokens for the prompt control
    //stuff without having to format it all into a single buffer.  This is nice because all of the <|im_start|>user
    //and whatnot can just be templated and we can insert a chunk for the inputted prompt.  And then we just
    //iterate over the chunks as well as the tokens in them when feeding the prompt to the model, which is trivial overhead.

    //Note: It's okay to leave a chunk as NULL.  It will be safely ignored and skipped over :)
    //Convention note: Strings of tokens are terminated with -1.  All chunks are strings of tokens (or *should be*, at least).


    //The size of the array; increase if you need more, everything works off of it
    int num_prompt_chunks = 4;

    //Allocate and init
    int *prompt_chunks[num_prompt_chunks];
    for (int i = 0; i < num_prompt_chunks; i++) {
        prompt_chunks[i] = NULL;
    }



    //Define some cookie-cutter prompt chunks we'll need for formatting turns and whatnot properly
    //Later these will be generated properly from the tokenizer definition with the special tokens, but for now?
    //Just hard-code the thing and move on


    //Note that this chunk has a *leading* newline token.  This is a jank workaround to insert a newline after the model ends its
    //turn, and it works, but it also inserts a newline before the very first user turn.  Shouldn't be a problem though.
    /*
    198: "Ċ"
    151644: <|im_start|>
    872: "user"
    198: "Ċ"
    */
    int user_turn_start[] = {198, 151644, 872, 198, -1};

    /*
    151645: <|im_end|>
    198: "Ċ"
    151644: <|im_start|>
    77091: "assistant"
    198: "Ċ"
    */
    int user_turn_end_and_assistant_turn_start[] = {151645, 198, 151644, 77091, 198, -1};

    /*
    151667: <think>
    271: "ĊĊ"
    151668: </think>
    271: "ĊĊ"
    */
    int explicitly_disable_thinking[] = {151667, 271, 151668, 271, -1};



    //Assemble the prompt

    //This is which array to replace with the user input for the turn
    //Just making it a variable here instead of hard-coding it
    int user_input_index = 1;

    prompt_chunks[0] = user_turn_start;
    prompt_chunks[1] = NULL;                //User input goes here
    prompt_chunks[2] = user_turn_end_and_assistant_turn_start;
    prompt_chunks[3] = explicitly_disable_thinking;      //Replace with NULL for the Qwen3-Instruct-2507 models; they don't understand <think> and </think>






    //Enter chat loop!
    printf("\nUse Ctrl-K to stop generation, and Ctrl-C to exit\n\n");
    while (1) {

        //Get user input
        handleCLI(linebuf, INPUT_BUFFER_SIZE, ">>> ", NULL, 0);

        //Skip null inputs
        if (strlen(linebuf) == 0) {
            continue;
        }



        //Was the input a command?  Check if it was

        //Clear the context
        if (strcmp(linebuf, "/clear") == 0) {
            w->num_tokens = 0;
            printf("Context cleared\n");
            continue;
        }

        //Show how full the context is (how much "free space" is left)
        else if (strcmp(linebuf, "/free") == 0) {
            printf("Context is %d/%d tokens full\n", w->num_tokens, w->max_tokens);
            continue;
        }

        //Dump all tokens in context
        else if (strcmp(linebuf, "/dumpcx") == 0) {
            if (w->num_tokens > 0) {
                for (int i = 0; i < w->num_tokens; i++) {
                    int token = w->token_buf[i];       
                    if (vocab_strings[token] != NULL) {
                        printf("%d: %s\n", token, vocab_strings[token]);
                    } else {
                        printf("%d: \e[90m<unprintable>\e[0m\n", token);
                    }
                }
            }
            else {
                printf("Context empty\n");
            }
            continue;
        }

        //Print the sampler parameters
        if (strcmp(linebuf, "/params") == 0) {
            print_sampler_parameters(m);
            continue;
        }


        //Okay, so, it's not a command.  Process the text and feed it to the model then.



        //Tokenize the input string
        int *tokens = tokenize_string(linebuf, merges, byte_to_token);
        if (tokens == NULL) {
            printf("Failed to tokenize input string!\n");
            continue;
        }

        //Insert the user input into the prompt
        prompt_chunks[user_input_index] = tokens;


        //Go through and count the tokens in the prompt for the UI reporting while processing the prompt
        int num_tokens_in_prompt = 0;
        for (int chunk_num = 0; chunk_num < num_prompt_chunks; chunk_num++) {

            //Skip empty chunks
            if (prompt_chunks[chunk_num] == NULL) {
                continue;
            }

            int *chunk = prompt_chunks[chunk_num];

            int i = 0;
            while (chunk[i] != -1) {
                i++;
                num_tokens_in_prompt++;
            }

        }




        //Feed the prompt to the model and report progress along the way
        int ui_current_token = 0;     //Counter to tell the user how far along the prompt processing we are
        uint8_t fail = 0;
        for (int chunk_num = 0; chunk_num < num_prompt_chunks; chunk_num++) {

            //Skip empty chunks
            if (prompt_chunks[chunk_num] == NULL) {
                continue;
            }

            int *chunk = prompt_chunks[chunk_num];

            int i = 0;
            while (chunk[i] != -1) {

                //If we run out of context, set fail flag and break out
                if (process_inference_for_token(m, w, chunk[i], 0) == -1) {
                    fail = 1;
                    goto breakout;
                }

                printf("\e[2K\e[90mProcessing prompt tokens %d/%d\r\e[0m", ui_current_token++, num_tokens_in_prompt);
                i++;

            }

        }
        breakout:


        //Erase status line once done processing the prompt
        printf("\e[2K");


        //Did we run out of context while prefilling the prompt?  If so, complain
        if (fail) {
            free(tokens);                             //Don't leak
            prompt_chunks[user_input_index] = NULL;   //Don't dangle
            printf("Context full!\n");
            continue;
        }

        printf("\n");


        //UGLY HACK
        //Due to the way I structured the statefulness of the inference engine, it's kinda jank to move from
        //feeding the model a prompt to actually doing autoregressive generation.  So, my solution here is to
        //manually step the model back by one token and re-reun the last forward pass.  That means we do the
        //forward pass on the last token of the prompt twice, but whatever.
        //Note: This affects the PRNG for sampling.  Keep that in mind for reproducability if this code changes later.
        w->num_tokens--;
        int current_token = w->token_buf[w->num_tokens];




        //Do some stuff to make stdin non-blocking on reads so we can poll it in the following loop
        int old_stdin_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
        fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags | O_NONBLOCK);

        //Do generation!
        while (1) {

            //Do the thing
            current_token = process_inference_for_token(m, w, current_token, 1);


            //Check if the user tapped ^K during generation
            //If they did, we want to break out, and I'm gonna do this
            //the jank way by pretending the model just generated a stop token
            //because that also inserts the stop token into the context and ends the turn cleanly
            //Note that this loop will always consume all characters waiting in stdin before exiting
            //We want this behavior because it prevents a bunch of random stuff from being entered into the command buffer
            //when the model ends its turn if the user pressed any keys while the model was generating
            char c;
            while ((c = getchar()) != EOF) {
                if (c == C('K')) {
                    current_token = m->stop_token;
                }
            }

            //Check if context is full or if the model generated a stop token
            if (current_token == -1 || current_token == m->stop_token) {

                //Make sure to add the stop token to the context instead of dropping it (whoops)
                if (current_token == m->stop_token) {
                    process_inference_for_token(m, w, current_token, 0);
                }

                break;
            }

            //Print out the generated token, or just print out its numeric index, delimited by angle brackets
            //and colorized output if that token doesn't have a vocab string (which shouldn't happen normally
            //unless the model is flipping out and generating weird stuff)
            if (current_token >= 0 && vocab_strings[current_token] != NULL) {
                print_vocab_string(vocab_strings[current_token]);
            } else {
                printf("\e[90m<%d>\e[0m", current_token);
            }

        }


        //Restore stdin flags to blocking mode
        fcntl(STDIN_FILENO, F_SETFL, old_stdin_flags);

        printf("\n\n\n");


        //Check if we stopped generating because we ran out of context, and if we did, complain
        if (current_token == -1) {
            printf("Context full!\n");
        }



        //Don't forget to clean up :)
        free(tokens);
        prompt_chunks[user_input_index] = NULL;



    }




}





