/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LOGGER_HPP
#define LOGGER_HPP

#include <iostream>
#include <iomanip>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace LOGGER
{
    const char *const INFO    = "\033[0;37m[INFO]   \033[0m ";
    const char *const WARNING = "\033[0;33m[WARNING]\033[0m ";
    const char *const ERROR   = "\033[0;31m[ERROR]  \033[0m ";
    const char *const DEBUG   = "\033[0;32m[DEBUG]  \033[0m ";
    const char *const NOTE    = "\033[0;34m[NOTE]   \033[0m ";

     
    const char *const PROGRESS_BAR_COLOR = "\033[36m";  
    const char *const COLOR_RESET = "\033[0m";

     



    inline int GetTerminalWidth()
    {
        struct winsize w;
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 0)
        {
            return w.ws_col;
        }
        return 80;  
    }

     





    inline void PrintProgress(float percent, const std::string& description)
    {
        if (percent >= 1.0f)
        {
             
            std::cout << "\r\033[K" << INFO << description << " completed" << std::endl;
            return;
        }

        int term_width = GetTerminalWidth();

         
        int fixed_overhead = 22;

         
        int desc_length = description.length();

         
        int remaining_space = term_width - fixed_overhead - desc_length;

         
        int bar_width = remaining_space;

         
        if (bar_width < 5)
        {
            bar_width = 5;   
        }
        else if (bar_width > 50)
        {
            bar_width = 50;   
        }

        int filled = static_cast<int>(percent * bar_width);
        if (filled > bar_width) filled = bar_width;

        std::string bar;
        for (int i = 0; i < bar_width; ++i)
        {
            bar += (i < filled) ? "█" : "░";
        }

         
        std::cout << "\r\033[K" << INFO << "[" << PROGRESS_BAR_COLOR << bar << COLOR_RESET << "] "
                  << std::fixed << std::setprecision(2) << (percent * 100) << "% - " << description << std::flush;
    }
}

#endif  

